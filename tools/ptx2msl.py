#!/usr/bin/env python3
"""ptx2msl: translate NVIDIA PTX into a sillyCUDA driver-API module.

    ptx2msl.py kernel.ptx -o kernel.module

This is what cuModuleLoadData does with PTX (the "JIT"): each .entry becomes a
Metal kernel. Registers become locals; branches become a loop around a switch
on a program counter (MSL has no goto); .shared variables live in one
threadgroup byte array addressed by offset; global addresses are real device
addresses (Metal allows integer <-> device pointer casts).

ponytail: a scalar subset of PTX (integer/float arithmetic, compares, selects,
conversions, scalar loads/stores, bar.sync, branches). No fp64, vectors,
atomics, textures, calls or 32-bit addressing; anything else is reported by
name. Add opcodes as programs need them.
"""
import json
import re
import sys

TYPES = {"s8": "char", "u8": "uchar", "b8": "uchar", "s16": "short", "u16": "ushort", "b16": "ushort",
         "s32": "int", "u32": "uint", "b32": "uint", "s64": "long", "u64": "ulong", "b64": "ulong",
         "f32": "float", "pred": "bool"}
SIZES = {"char": 1, "uchar": 1, "short": 2, "ushort": 2, "int": 4, "uint": 4, "long": 8, "ulong": 8, "float": 4,
         "bool": 1}
SPECIAL = {"tid": "threadIdx", "ntid": "blockDim", "ctaid": "blockIdx", "nctaid": "gridDim"}
CMP = {"eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">=",
       "lo": "<", "ls": "<=", "hi": ">", "hs": ">=",  # unsigned spellings
       "equ": "==", "neu": "!=", "ltu": "<", "leu": "<=", "gtu": ">", "geu": ">="}  # float, unordered: ponytail
BINOP = {"add": "+", "sub": "-", "and": "&", "or": "|", "xor": "^", "shl": "<<", "shr": ">>", "div": "/", "rem": "%"}
ROUND_TO_INT = {"rni": "rint", "rzi": "trunc", "rmi": "floor", "rpi": "ceil"}

PREAMBLE = """#include <metal_stdlib>
using namespace metal;
"""


class PtxError(Exception):
    pass


def ctype(t):
    if t == "f64":
        raise PtxError("f64 (Apple GPUs have no double precision)")
    if t not in TYPES:
        raise PtxError(f"type .{t}")
    return TYPES[t]


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def reg(name):
    return "_" + name.lstrip("%").replace(".", "_").replace("$", "S")


class Entry:
    def __init__(self, name, params, body, shared, shared_size):
        self.name, self.params, self.shared, self.shared_size = name, params, shared, shared_size
        self.regs = {}  # name -> C type
        self.labels = {}
        self.instrs = []  # (pred, opcode parts, operands)
        for stmt in [s.strip() for s in re.split(r";|\n", body)]:
            if not stmt:
                continue
            if m := re.match(r"^([$\w]+):\s*(.*)$", stmt):
                self.labels[m.group(1)] = len(self.labels) + 1
                self.instrs.append(("label", m.group(1)))
                stmt = m.group(2).strip()
                if not stmt:
                    continue
            if stmt.startswith(".reg"):
                self.declare(stmt)
            elif stmt.startswith((".loc", ".pragma", ".maxntid", ".reqntid", ".minnctapersm", ".maxnreg")):
                continue
            elif stmt.startswith(".local"):
                raise PtxError(".local memory")
            elif stmt.startswith("."):
                raise PtxError(f"directive {stmt.split()[0]}")
            else:
                self.instrs.append(("op", stmt))

    def declare(self, stmt):
        m = re.match(r"\.reg\s+\.(\w+)\s+(.*)", stmt)
        t = ctype(m.group(1))
        for item in m.group(2).split(","):
            item = item.strip()
            if r := re.fullmatch(r"(%\w+)<(\d+)>", item):
                for i in range(int(r.group(2))):
                    self.regs[f"{r.group(1)}{i}"] = t
            else:
                self.regs[item] = t


def parse(text):
    text = strip_comments(text)
    shared = {}  # name -> (alignment, bytes)
    for m in re.finditer(r"^\s*\.shared\s+(?:\.align\s+(\d+)\s+)?\.(\w+)\s+([$\w]+)\s*\[\s*(\d+)\s*\]", text, re.M):
        align, elem, name, count = int(m.group(1) or 4), m.group(2), m.group(3), int(m.group(4))
        shared[name] = (align, SIZES[ctype(elem)] * count)
    if re.search(r"^\s*\.extern\s+\.shared", text, re.M):
        raise PtxError("dynamic (.extern) shared memory")
    if re.search(r"^\s*\.address_size\s+32", text, re.M):
        raise PtxError("32-bit addressing")
    entries = []
    for m in re.finditer(r"\.entry\s+([$\w]+)\s*\(([^)]*)\)\s*(?:\.\w+[^{]*)?\{", text):
        depth, i = 1, m.end()
        while depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        params = []
        for p in m.group(2).split(","):
            if p.strip():
                pm = re.match(r"\s*\.param\s+(?:\.align\s+\d+\s+)?\.(\w+)\s+([$\w]+)\s*$", p)
                if not pm:
                    raise PtxError(f"parameter '{p.strip()}'")
                params.append((pm.group(2), pm.group(1)))
        body, layout, offset = text[m.end():i - 1], {}, 0
        for name, (align, size) in shared.items():  # this entry's shared variables, by offset
            if re.search(rf"(?<![$\w]){re.escape(name)}(?![$\w])", body):
                offset = (offset + align - 1) // align * align
                layout[name] = offset
                offset += size
        entries.append(Entry(m.group(1), params, body, layout, offset))
    if not entries:
        raise PtxError("no .entry functions")
    return entries


def split_operands(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch == "," and not depth:
            out.append(cur.strip())
            cur = ""
            continue
        depth += {"[": 1, "]": -1, "{": 1, "}": -1}.get(ch, 0)
        cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def address_regs(e, instr):
    """Registers used as the base of global loads/stores in a statement."""
    op = instr.split(None, 1)
    if len(op) < 2 or not re.match(r"(ld|st)(\.global)?\.", op[0]) or ".shared" in op[0] or ".param" in op[0]:
        return []
    return re.findall(r"\[\s*(%\w+)", op[1])


def pointer_params(e):
    """u64 params whose value flows into a global address are pointers; the
    rest (size_t and the like) are plain values."""
    flows = []  # (dest, [sources]) for address-preserving ops
    for kind, stmt in e.instrs:
        if kind != "op":
            continue
        stmt = re.sub(r"^@!?%\w+\s+", "", stmt)
        opcode, _, rest = stmt.partition(" ")
        ops = split_operands(rest)
        if re.match(r"(add|sub|mov|cvt|cvta|mad)\b", opcode) and ops:
            flows.append((ops[0], [o for o in ops[1:] if o.startswith("%")], opcode))
    addresses = {r for kind, stmt in e.instrs if kind == "op" for r in address_regs(e, re.sub(r"^@!?%\w+\s+", "", stmt))}
    pointers = set()
    for name, t in e.params:
        if t not in ("u64", "b64", "s64"):
            continue
        tainted = {ops[0] for kind, stmt in e.instrs if kind == "op"
                   for opcode, _, rest in [re.sub(r"^@!?%\w+\s+", "", stmt).partition(" ")]
                   for ops in [split_operands(rest)]
                   if opcode.startswith("ld.param") and len(ops) > 1 and re.search(rf"\[\s*{re.escape(name)}\s*(\+|\])", ops[1])}
        changed = True
        while changed:
            changed = False
            for dest, srcs, _ in flows:
                if dest not in tainted and any(s in tainted for s in srcs):
                    tainted.add(dest)
                    changed = True
        if tainted & addresses:
            pointers.add(name)
    return pointers


class Translator:
    def __init__(self, e):
        self.e = e
        self.pointers = pointer_params(e)
        self.ptypes = dict(e.params)

    def value(self, o, t=None):
        """Operand as a C expression, cast to t if given."""
        if o.startswith("%"):
            if m := re.fullmatch(r"%(tid|ntid|ctaid|nctaid)\.([xyz])", o):
                expr = f"{SPECIAL[m.group(1)]}.{m.group(2)}"
            elif o in self.e.regs:
                expr = reg(o)
            else:
                raise PtxError(f"register {o}")
        elif m := re.fullmatch(r"0[fF]([0-9a-fA-F]{8})", o):
            expr = f"as_type<float>(0x{m.group(1)}u)"
        elif re.fullmatch(r"0[dD][0-9a-fA-F]{16}", o):
            raise PtxError("f64 immediate")
        elif re.fullmatch(r"-?(0[xX][0-9a-fA-F]+|\d+)[uU]?", o):
            expr = o.rstrip("uU")
        elif re.fullmatch(r"-?\d+\.\d*(e-?\d+)?", o):
            expr = o + "f"
        elif o in self.e.shared:
            expr = f"{self.e.shared[o]}ul"  # shared symbol: its offset in the threadgroup array
        else:
            raise PtxError(f"operand {o}")
        return f"(({t}){expr})" if t else expr

    def dest(self, o, expr):
        if o not in self.e.regs:
            raise PtxError(f"destination {o}")
        return f"{reg(o)} = ({self.e.regs[o]})({expr});"

    def address(self, o, space):
        m = re.fullmatch(r"\[\s*([%$\w]+)\s*(?:([+-])\s*(-?\w+))?\s*\]", o)
        if not m:
            raise PtxError(f"address {o}")
        base, sign, off = m.groups()
        if space == "param":
            if base not in self.ptypes or off:
                raise PtxError(f"param address {o}")
            return base
        b = self.value(base, "ulong") if base.startswith("%") else self.value(base)
        if base in self.e.shared and space not in ("shared",):
            raise PtxError(f"shared symbol {base} used as a {space} address")
        return f"({b} {sign} {off})" if off else b

    def ptr(self, space, t, addr):
        if space == "shared":
            return f"(*(threadgroup {t}*)(__sm + {addr}))"
        if space in ("global", ""):
            return f"(*(device {t}*)({addr}))"
        raise PtxError(f"state space .{space}")

    def instr(self, stmt):
        pred = ""
        if m := re.match(r"^@(!?)(%\w+)\s+(.*)$", stmt):
            pred = f"if ({'!' if m.group(1) else ''}{self.value(m.group(2))}) "
            stmt = m.group(3)
        opcode, _, rest = stmt.partition(" ")
        ops = split_operands(rest)
        parts = opcode.split(".")
        code = self.body(parts, ops, opcode)
        return f"{pred}{{ {code} }}" if pred else code

    def body(self, parts, ops, opcode):
        op = parts[0]
        mods = parts[1:]
        types = [m for m in mods if m in TYPES or m == "f64"]
        t = ctype(types[-1]) if types else None
        if op == "bra":
            if ops[0] not in self.e.labels:
                raise PtxError(f"label {ops[0]}")
            return f"__pc = {self.e.labels[ops[0]]}; continue;"
        if op in ("exit", "ret"):
            return "return;"
        if op == "bar" or op == "barrier":
            return "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);"
        if op == "membar":
            return "threadgroup_barrier(mem_flags::mem_device);"
        if op == "ld":
            space = next((m for m in mods if m in ("param", "global", "shared", "const", "local")), "")
            if space == "param":
                p = self.address(ops[1], "param")
                src = f"(ulong){p}" if p in self.pointers else p
                return self.dest(ops[0], src)
            return self.dest(ops[0], self.ptr(space, t, self.address(ops[1], space)))
        if op == "st":
            space = next((m for m in mods if m in ("global", "shared", "local")), "")
            return f"{self.ptr(space, t, self.address(ops[0], space))} = {self.value(ops[1], t)};"
        if op == "mov":
            return self.dest(ops[0], self.value(ops[1], t))
        if op == "cvt" or op == "cvta":
            if op == "cvta":
                if "global" not in mods:
                    raise PtxError(opcode)
                return self.dest(ops[0], self.value(ops[1]))
            dt, st = ctype(types[0]), ctype(types[1])
            x = self.value(ops[1], st)
            rnd = next((ROUND_TO_INT[m] for m in mods if m in ROUND_TO_INT), None)
            if rnd:
                x = f"{rnd}({x})"
            if "sat" in mods and dt == "float":
                x = f"saturate((float){x})"
            return self.dest(ops[0], f"({dt}){x}")
        if op == "setp":
            cmp = next(m for m in mods if m in CMP)
            if len(ops) != 3:
                raise PtxError(f"{opcode} with a combined predicate")
            return self.dest(ops[0], f"{self.value(ops[1], t)} {CMP[cmp]} {self.value(ops[2], t)}")
        if op == "selp":
            return self.dest(ops[0], f"{self.value(ops[3])} ? {self.value(ops[1], t)} : {self.value(ops[2], t)}")
        if op in ("neg", "not", "abs", "sqrt", "rsqrt", "rcp", "sin", "cos", "ex2", "lg2"):
            x = self.value(ops[1], t)
            expr = {"neg": f"-{x}", "not": f"~{x}", "abs": f"abs({x})", "sqrt": f"sqrt({x})",
                    "rsqrt": f"rsqrt({x})", "rcp": f"(1.0f / {x})", "sin": f"sin({x})", "cos": f"cos({x})",
                    "ex2": f"exp2({x})", "lg2": f"log2({x})"}[op]
            return self.dest(ops[0], expr)
        if op in ("min", "max"):
            return self.dest(ops[0], f"{op}({self.value(ops[1], t)}, {self.value(ops[2], t)})")
        if op in BINOP:
            a, b = self.value(ops[1], t), self.value(ops[2], "uint" if op in ("shl", "shr") else t)
            return self.dest(ops[0], f"{a} {BINOP[op]} {b}")
        if op in ("mul", "mad", "mul24", "mad24", "fma"):
            a, b = self.value(ops[1], t), self.value(ops[2], t)
            if op in ("mul24", "mad24"):
                a, b = (f"(({t})({x} << 8) >> 8)" if t == "int" else f"({x} & 0xffffffu)" for x in (a, b))
            if "wide" in mods:
                wt = {"int": "long", "uint": "ulong", "short": "int", "ushort": "uint"}[t]
                a, b = f"(({wt}){a})", f"(({wt}){b})"
                t = wt
            prod = f"mulhi({a}, {b})" if "hi" in mods else f"{a} * {b}"
            if op in ("mad", "mad24", "fma"):
                prod = f"{prod} + {self.value(ops[3], t)}"
                if op == "fma":
                    prod = f"fma({a}, {b}, {self.value(ops[3], t)})"
            return self.dest(ops[0], prod)
        raise PtxError(f"instruction {opcode}")

    def kernel(self):
        e = self.e
        args = []
        for i, (name, ptype) in enumerate(e.params):
            if name in self.pointers:
                args.append(f"device uchar* {name} [[buffer({i})]]")
            else:
                args.append(f"constant {ctype(ptype)}& {name} [[buffer({i})]]")
        args += ["uint3 threadIdx [[thread_position_in_threadgroup]]", "uint3 blockIdx [[threadgroup_position_in_grid]]",
                 "uint3 blockDim [[threads_per_threadgroup]]", "uint3 gridDim [[threadgroups_per_grid]]"]
        lines = [f"kernel void {e.name}({', '.join(args)}) {{"]
        if e.shared_size:
            lines.append(f"    threadgroup uint4 __sm16[{(e.shared_size + 15) // 16}];  // 16-byte aligned")
            lines.append("    threadgroup uchar* __sm = (threadgroup uchar*)__sm16;")
        for r, t in e.regs.items():
            lines.append(f"    {t} {reg(r)} = 0;")
        lines += ["    uint __pc = 0;", "    while (true) {", "    switch (__pc) {", "    case 0:"]
        for kind, stmt in e.instrs:
            if kind == "label":
                lines.append(f"    case {e.labels[stmt]}:")
            else:
                lines.append(f"        {self.instr(stmt)}")
        lines += ["        return;", "    }", "    }", "}"]
        return "\n".join(lines) + "\n"

    def layout(self):
        out = []
        for name, ptype in self.e.params:
            if name in self.pointers:
                out.append(dict(size=8, align=8, kind="pointer"))
            else:
                size = SIZES[ctype(ptype)]
                out.append(dict(size=size, align=size, kind="value"))
        return out


def module(ptx):
    kernels = {}
    for e in parse(ptx):
        try:
            tr = Translator(e)
            kernels[e.name] = dict(msl=PREAMBLE + tr.kernel(), lib=None, params=tr.layout())
        except PtxError as err:
            raise PtxError(f"kernel '{e.name}': unsupported PTX: {err}") from None
    return "SILLYMOD1\n" + json.dumps(dict(kernels=kernels, formats={}))


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[2] != "-o":
        sys.exit("usage: ptx2msl.py kernel.ptx -o kernel.module")
    try:
        with open(sys.argv[1]) as f:
            out = module(f.read())
    except PtxError as err:
        sys.exit(f"ptx2msl: error: {err}")
    with open(sys.argv[3], "w") as f:
        f.write(out)
