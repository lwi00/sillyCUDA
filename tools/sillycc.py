#!/usr/bin/env python3
"""sillycc: turn a .cu file into host C++ that runs its kernels on Metal.

__global__ kernels (plus the __device__ helpers they share) become MSL source
embedded in the host file; launches `k<<<grid, block, smem, stream>>>(args)`
become silly_launch(...) calls. tools/silly_device.metal supplies the device
library every kernel gets.

Supported on the device side: __device__ helpers (templated too), templated
kernels, static and extern __shared__ memory, barriers, warp shuffles and
votes, int/uint/float atomics and cuda::atomic_ref, __constant__ symbols,
printf and assert, cooperative groups (block, tiles), cub::BlockReduce, fp16,
texture and surface objects, __shared__ inside helpers (called from kernels),
common math intrinsics. `--module` writes a driver-API module instead.

ponytail: brace/regex matching, not a real C++ parser. Template kernels need
explicit <args> at launch; no __constant__ inside __device__ helpers, no
forward-declared kernels, one extern __shared__ array per kernel, texture
objects only used directly in kernels, no fp64 (Metal has none). Swap in
libclang when these bite.
"""
import json
import os
import itertools
import re
import subprocess
import sys
import tempfile

# Kernel-only values that helpers receive as extra trailing args when they use them.
# __silly_status is the printf/assert buffer the runtime binds at index 30.
BUILTIN_NAMES = ("threadIdx", "blockIdx", "blockDim", "gridDim", "__silly_status")
BUILTIN_PARAMS = ("uint3 threadIdx", "uint3 blockIdx", "uint3 blockDim", "uint3 gridDim",
                  "device atomic_uint* __silly_status")
BUILTIN_ARGS = ("uint3 threadIdx [[thread_position_in_threadgroup]]", "uint3 blockIdx [[threadgroup_position_in_grid]]",
                "uint3 blockDim [[threads_per_threadgroup]]", "uint3 gridDim [[threadgroups_per_grid]]",
                "device atomic_uint* __silly_status [[buffer(30)]]")
LIBRARY_BUILTIN_USERS = {"this_thread_block"}  # silly_device.metal functions taking the builtins
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "silly_device.metal")) as _f:
    DEVICE_LIBRARY = _f.read()


def _atomics():
    """CUDA atomics as MSL overloads for device and threadgroup memory."""
    out = []
    relaxed = "memory_order_relaxed"
    for asp in ("device", "threadgroup"):
        for t in ("int", "uint"):
            p, a = f"{asp} {t}* p", f"({asp} atomic_{t}*)p"
            for fn in ("Add", "Sub", "Max", "Min", "And", "Or", "Xor"):
                out.append(f"inline {t} atomic{fn}({p}, {t} v) "
                           f"{{ return atomic_fetch_{fn.lower()}_explicit({a}, v, {relaxed}); }}")
            out.append(f"inline {t} atomicExch({p}, {t} v) {{ return atomic_exchange_explicit({a}, v, {relaxed}); }}")
            if t == "uint":  # wrapping counters: CAS until our update lands
                for fn, nv in (("Inc", "o >= v ? 0u : o + 1"), ("Dec", "(o == 0 || o > v) ? v : o - 1")):
                    out.append(f"inline uint atomic{fn}({p}, uint v) {{ uint o = atomic_load_explicit({a}, {relaxed}); "
                               f"while (!atomic_compare_exchange_weak_explicit({a}, &o, {nv}, {relaxed}, {relaxed})) {{}} "
                               f"return o; }}")
            # CUDA's CAS is strong; retry the weak one until it fails for real.
            out.append(f"inline {t} atomicCAS({p}, {t} cmp, {t} v) {{ {t} e = cmp; "
                       f"while (!atomic_compare_exchange_weak_explicit({a}, &e, v, {relaxed}, {relaxed}) && e == cmp) {{}} "
                       f"return e; }}")
    out.append(f"inline float atomicAdd(device float* p, float v) "
               f"{{ return atomic_fetch_add_explicit((device atomic_float*)p, v, {relaxed}); }}")
    # threadgroup atomic_float has no fetch_add: CAS on the bit pattern.
    out.append(f"inline float atomicAdd(threadgroup float* p, float v) {{ "
               f"threadgroup atomic_uint* a = (threadgroup atomic_uint*)p; uint o = atomic_load_explicit(a, {relaxed}); "
               f"while (!atomic_compare_exchange_weak_explicit(a, &o, as_type<uint>(as_type<float>(o) + v), {relaxed}, {relaxed})) {{}} "
               f"return as_type<float>(o); }}")
    # One GPU, one address space: system- and block-scoped atomics are the plain ones.
    for fn in ("Add", "Sub", "Max", "Min", "And", "Or", "Xor", "Exch", "CAS", "Inc", "Dec"):
        out += [f"#define atomic{fn}_system atomic{fn}", f"#define atomic{fn}_block atomic{fn}"]
    return "\n".join(out)


MATH = {f"{f}f": f for f in "sqrt rsqrt exp exp2 log log2 log10 pow sin cos tan tanh atan2 floor ceil round trunc fabs fmin fmax fmod "
            "asin acos atan sinh cosh asinh acosh atanh copysign fdim fma".split()}
MATH.update({"__expf": "fast::exp", "__logf": "fast::log", "__sinf": "fast::sin", "__cosf": "fast::cos",
             "__powf": "fast::pow"})

PRELUDE = "\n".join([
    "#include <metal_stdlib>",
    "using namespace metal;",
    *(f"#define {k} {v}" for k, v in MATH.items()),
    "#define __fdividef(a, b) ((a) / (b))",
    "#define __shared__ threadgroup",
    "#define __restrict__",
    "#define __forceinline__ inline",
    "#define __host__",  # qualifiers on methods of forwarded structs
    "#define __device__",
    "#define __inline__ inline",
    "#define __saturatef(x) saturate(x)",
    "#define __align__(n) alignas(n)",
    "#define __grid_constant__",
    "#define NULL nullptr",
    "#define __syncthreads() threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)",
    "#define __syncwarp(...) simdgroup_barrier(mem_flags::mem_threadgroup)",
    "#define warpSize 32",  # Apple GPU SIMD-group width
    "#define __shfl_sync(m, v, l) simd_shuffle(v, (ushort)(l))",
    "#define __shfl_down_sync(m, v, d) simd_shuffle_down(v, (ushort)(d))",
    "#define __shfl_up_sync(m, v, d) simd_shuffle_up(v, (ushort)(d))",
    "#define __shfl_xor_sync(m, v, d) simd_shuffle_xor(v, (ushort)(d))",
    "#define __any_sync(m, p) simd_any(p)",
    "#define __all_sync(m, p) simd_all(p)",
    "#define __ballot_sync(m, p) ((uint)(ulong)simd_ballot(p))",
    "#define __activemask() ((uint)(ulong)simd_active_threads_mask())",
    "#define __popc(x) popcount((uint)(x))",
    "#define __popcll(x) popcount((ulong)(x))",
    "#define __clz(x) clz((int)(x))",
    "#define __ffs(x) ((x) ? ctz((int)(x)) + 1 : 0)",
    "#define __brev(x) reverse_bits((uint)(x))",
    "#define __any(p) simd_any(p)",
    "#define __all(p) simd_all(p)",
    "#define __ballot(p) ((uint)(ulong)simd_ballot(p))",
    # (T*)p keeps p's address space: MSL pointer types must name one.
    "template <typename T, typename U> inline device T* __silly_cast(device U* p) { return (device T*)p; }",
    "template <typename T, typename U> inline threadgroup T* __silly_cast(threadgroup U* p) { return (threadgroup T*)p; }",
    "template <typename T, typename U> inline constant T* __silly_cast(constant U* p) { return (constant T*)p; }",
    "template <typename T, typename U> inline thread T* __silly_cast(thread U* p) { return (thread T*)p; }",
    _atomics(),
    DEVICE_LIBRARY,
])

QUALS = r"(?:__host__|__device__|__forceinline__|__noinline__|inline|static)"
DEVFN = re.compile(rf"(?:template\s*<([^<>]*)>\s*)?((?:\b{QUALS}\s+)+)([\w\s*&:<>,]*?)\b(\w+)\s*\(")
LAUNCH_BOUNDS = r"__launch_bounds__\s*\([^)]*\)\s*"
KERNEL = re.compile(r'(?:template\s*<([^<>]*)>\s*)?(?:(?:static|inline|extern\s+"C")\s+)*__global__\s+'
                    rf'(?:(?:static|inline|{LAUNCH_BOUNDS})\s*)*void\s+(?:{LAUNCH_BOUNDS})?(\w+)\s*\(')
LAUNCH = re.compile(r"(\w+)\s*(?:<([^<>]*)>)?\s*<<<")
INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*"([^"]+)"[^\n]*$', re.M)
CONSTANT = re.compile(r"__constant__\s+([\w\s]+?)\s+(\w+)\s*((?:\[[^\]]*\])*)\s*(?:=[^;]*)?;")
EXTERN_SHARED = re.compile(r"extern\s+__shared__\s+(?:__align__\(\d+\)\s*)?([\w\s]+?)\s+(\w+)\s*\[\s*\]\s*;")
# File-scope namespace directives device code relies on (cg::, cub::, cuda::).
NS_LINE = re.compile(r"^[ \t]*(?:using\s+namespace\s+|namespace\s+\w+\s*=\s*)(?:cooperative_groups|cub|cuda)\b[^;\n]*;", re.M)
CUB_ALIAS = re.compile(r"(?:using\s+(\w+)\s*=\s*(?:typename\s+)?cub::BlockReduce\s*<[^;]*>\s*;"
                       r"|typedef\s+(?:typename\s+)?cub::BlockReduce\s*<[^;]*>\s*(\w+)\s*;)")
# Host-file macros and file-scope scalar constants that device code may use (TILE, RADIUS, ...).
DEFINE = re.compile(r"^[ \t]*#define(?:\\\n|\\.|[^\n\\])*", re.M)  # follows `\` line continuations
FILE_CONST = re.compile(r"^(?:static\s+)?(?:constexpr|const)\s+((?:unsigned\s+)?(?:int|float|uint|size_t|long))\s+(\w+)\s*=\s*([^;]+);", re.M)
# `float* p = ...` inside device code: MSL needs an address space, `auto` infers it.
PTR_LOCAL = re.compile(r"(^\s*|[;{}(]\s*)(?:const\s+)?(?:unsigned\s+)?\w+\s*\*\s*(?:__restrict__\s*)?(?=\w+\s*=[^=])", re.M)


def die(msg):
    sys.exit(f"sillycc: {msg}")


def same_lines(old, new):
    """Pad a replacement so host line numbers still match the .cu file."""
    return new + "\n" * max(0, old.count("\n") - new.count("\n"))


LITERAL = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'')


def code_chars(s, i=0):
    """(index, char) of s from i, skipping string and char literals."""
    while i < len(s):
        if s[i] in "\"'" and (m := LITERAL.match(s, i)):
            i = m.end()
            continue
        yield i, s[i]
        i += 1


def match(s, i, open_, close):
    """s[i] is open_; return the index just past its matching close."""
    depth = 0
    for j, c in code_chars(s, i):
        if c == open_:
            depth += 1
        elif c == close:
            depth -= 1
            if depth == 0:
                return j + 1
    die(f"unbalanced '{open_}'")


def split_top(s):
    """Split on commas not nested in brackets or inside literals."""
    parts, depth, start = [], 0, 0
    for j, c in code_chars(s):
        depth += c in "([{"
        depth -= c in ")]}"
        if c == "," and depth == 0:
            parts.append(s[start:j].strip())
            start = j + 1
    if s[start:].strip():
        parts.append(s[start:].strip())
    return parts


def split_params(s):
    """Split a declaration's parameter list: like split_top, but commas inside
    template arguments (Foo<A, B> x) don't split. 'void' alone is no parameters."""
    parts, depth, start = [], 0, 0
    for j, c in code_chars(s):
        depth += c in "([{<"
        depth -= c in ")]}>"
        if c == "," and depth == 0:
            parts.append(s[start:j].strip())
            start = j + 1
    if s[start:].strip():
        parts.append(s[start:].strip())
    return [] if parts == ["void"] else parts


TYPE_WORDS = {"int", "unsigned", "signed", "short", "long", "char", "bool", "float", "double", "half", "void",
              "size_t", "uint", "ushort", "uchar"}
_unnamed = itertools.count()


def param_default(p):
    """'int *c = NULL' -> 'NULL'; None without a default."""
    m = re.search(r"(?<![=!<>])=(?!=)", p)
    return p[m.end():].strip() if m else None


def parse_param(p):
    p = re.split(r"(?<![=!<>])=(?!=)", p, maxsplit=1)[0]  # drop a default value
    p = p.replace("__restrict__", "").strip()
    m = re.match(r"(.*?)(\w+)$", p, re.S)
    if not m or not m.group(1).strip() or m.group(2) in TYPE_WORDS or \
            (m.group(1).strip().endswith("::") or re.fullmatch(r"(?:const\s+)?\w+", p)):
        if not p:
            die(f"cannot parse parameter '{p}'")
        return " ".join(p.split()), f"__unnamed{next(_unnamed)}"  # unnamed parameter: type only
    return " ".join(m.group(1).split()), m.group(2)  # (type, name)


def uses(body, name):
    return re.search(rf"\b{name}\b", body) is not None


def call_re(name):
    """A call to `name`, with optional explicit template args (group 1)."""
    return re.compile(rf"\b{name}\s*(<[^;{{}}()]*?>)?\s*\(")


def add_const_args(body, helpers):
    """Calls to helpers that read __constant__ symbols pass them along: Metal
    binds those to kernel arguments, so helpers get them as parameters."""
    for f in helpers:
        if not f.get("consts"):
            continue
        pat, i = call_re(f["name"]), 0
        while m := pat.search(body, i):
            end = match(body, m.end() - 1, "(", ")")
            extra = (", " if body[m.end():end - 1].strip() else "") + ", ".join(n for _, n, _ in f["consts"])
            body = body[:end - 1] + extra + body[end - 1:]
            i = m.end()
    return body


def add_builtin_args(body, fns):
    """Calls to helpers that read threadIdx & co. get the builtins appended."""
    for f in fns:
        pat, i = call_re(f), 0
        while m := pat.search(body, i):
            end = match(body, m.end() - 1, "(", ")")
            extra = (", " if body[m.end():end - 1].strip() else "") + ", ".join(BUILTIN_NAMES)
            body = body[:end - 1] + extra + body[end - 1:]
            i = m.end()  # rescan inside the args for nested calls
    return body


PTR_CAST = re.compile(r"(?<![\w\s])(\s*)\(\s*((?:(?:const|volatile|unsigned|signed|long|short)\s+)*\w+(?:\s+const)?)\s*\*\s*\)")


def operand_end(s, i):
    """End of the unary expression starting at s[i] (after a cast)."""
    while i < len(s) and s[i] in " \t\n&*-!~+":
        i += 1
    if i < len(s) and s[i] == "(":
        i = match(s, i, "(", ")")
    else:
        m = re.match(r"[\w.]+", s[i:])
        if not m:
            die(f"cannot parse pointer cast operand near '{s[i:i + 30]}'")
        i += m.end()
    while True:  # postfix: [..], (..), .x, ->x
        j = i
        while j < len(s) and s[j] in " \t":
            j += 1
        if j < len(s) and s[j] in "[(":
            i = match(s, j, s[j], "]" if s[j] == "[" else ")")
        elif s.startswith(".", j) or s.startswith("->", j):
            m = re.match(r"(?:\.|->)\s*\w+", s[j:])
            i = j + m.end()
        else:
            return i


def rewrite_ptr_casts(body):
    """(T*)x -> __silly_cast<T>(x), which keeps x's address space."""
    i = 0
    while m := PTR_CAST.search(body, i):
        if re.search(r"\bsizeof\s*$", body[:m.start()]):
            i = m.end()
            continue
        end = operand_end(body, m.end())
        new = f"{m.group(1)}__silly_cast<{m.group(2)}>({body[m.end():end].strip()})"
        body = body[:m.start()] + new + body[end:]
        i = m.start() + len(new) - (end - m.end())
    return body


def device_code(body, needs_builtins):
    return add_builtin_args(PTR_LOCAL.sub(r"\1auto ", rewrite_ptr_casts(body)), needs_builtins)


def take_device_fns(src):
    """Strip __device__ helpers from host source; return (host, [fn dicts]). Methods
    inside structs/classes stay put: the struct itself is forwarded to Metal."""
    in_type = [(st, st + len(t)) for _, t, st in file_types(src) if re.search(r"\b(?:struct|class|union)\b", t)]
    fns, host, i = [], "", 0
    while m := DEVFN.search(src, i):
        if "__device__" not in m.group(2) or any(a <= m.start() < b for a, b in in_type):
            host += src[i:m.end()]
            i = m.end()
            continue
        pend = match(src, m.end() - 1, "(", ")")
        rest = src[pend:].lstrip()
        if rest.startswith(";"):  # prototype: MSL needs the definition before use anyway
            end = src.index(";", pend) + 1
            host += src[i:m.start()] + same_lines(src[m.start():end], "")
            i = end
            continue
        bstart = src.index("{", pend)
        bend = match(src, bstart, "{", "}")
        fns.append(dict(tmpl=m.group(1), ret=m.group(3).strip(), name=m.group(4),
                        params=split_params(src[m.end():pend - 1]), body=src[bstart:bend],
                        line=src.count("\n", 0, bstart) + 1))
        keep_on_host = "__host__" in m.group(2)
        host += src[i:bend] if keep_on_host else src[i:m.start()] + same_lines(src[m.start():bend], "")
        i = bend
    return host + src[i:], fns


SHARED_DECL = re.compile(r"(?<!extern )(?:static\s+)?__shared__\s+(?:__align__\(\d+\)\s*)?([^;=(){}\n]+?)[ \t]+(\w+)[ \t]*((?:\[[^\]\n]*\])*)[ \t]*;")


# Metal built-ins CUDA lacks: a CUDA program's own helper of the same name would be
# ambiguous with metal::name under `using namespace metal`, so it gets renamed.
METAL_ONLY_FNS = {"clamp", "saturate", "mix", "step", "smoothstep", "sign", "length", "length_squared", "dot",
                  "cross", "normalize", "distance", "distance_squared", "reflect", "refract", "faceforward",
                  "fract", "select", "all", "any", "rsqrt", "median3", "max3", "min3", "absdiff", "popcount",
                  "rotate", "extract_bits", "insert_bits", "reverse_bits", "mulhi", "madhi", "madsat",
                  "addsat", "subsat", "fmax3", "fmin3", "fmedian3", "radians", "degrees", "determinant",
                  "transpose", "fma"}


def rename_helper(name):
    return f"__silly_u_{name}" if name in METAL_ONLY_FNS else name


def rename_calls(body, helpers):
    for old in {f["orig"] for f in helpers if f["name"] != f["orig"]}:
        body = re.sub(rf"(?<![\w.:>]){old}(\s*(?:<[^;{{}}()]*?>)?\s*\()", rf"__silly_u_{old}\1", body)
    return body


def take_helper_shared(fn):
    """Metal only allows threadgroup variables at kernel scope. A helper's
    __shared__ variables move into a struct (templated like the helper) that
    each calling kernel declares once and passes by reference."""
    fn["shared"] = SHARED_DECL.findall(fn["body"])
    if fn["shared"]:
        fn["body"] = SHARED_DECL.sub(lambda m: same_lines(m.group(0), ""), fn["body"])


def shared_struct(fn):
    tmpl = (fn.get("tmpl") or "").strip()
    fields = " ".join(f"{' '.join(t.split())} {n}{d};" for t, n, d in fn["shared"])
    return (f"template <{tmpl}> " if tmpl else "") + f"struct __silly_sh_{fn['name']} {{ {fields} }};\n"


def add_shared_args(body, helpers, where):
    """Calls to helpers with __shared__ state get kernel-scope storage appended,
    one instance per helper instantiation (as CUDA has one per block)."""
    decls = {}
    for f in helpers:
        if not f["shared"]:
            continue
        templated = bool((f.get("tmpl") or "").strip())
        pat, i = call_re(f["name"]), 0
        while m := pat.search(body, i):
            if where != "kernel":
                die(f"{where}: calls __device__ '{f['orig']}', which has __shared__ variables; "
                    "only kernels may call such helpers")
            if templated and not m.group(1):
                die(f"call to '{f['orig']}' needs explicit template args (it has __shared__ variables)")
            ty = f"__silly_sh_{f['name']}{' '.join((m.group(1) or '').split())}"
            var = decls.setdefault(ty, f"__silly_sh{len(decls)}")
            end = match(body, m.end() - 1, "(", ")")
            extra = (", " if body[m.end():end - 1].strip() else "") + var
            body = body[:end - 1] + extra + body[end - 1:]
            i = m.end()
    return body, "".join(f"threadgroup {ty} {var};\n" for ty, var in decls.items())


def device_fn_msl(fn, needs_builtins):
    # Pointer params become template params so one helper works on device,
    # threadgroup and constant memory. Metal can't deduce a reference's address
    # space, so references get one overload per combination (capped).
    tparams, params, refs = [], [], []
    for p in fn["params"]:
        t, n = parse_param(p)
        if "*" in t:
            tparams.append(f"typename __P{len(tparams)}")
            params.append(f"__P{len(tparams) - 1} {n}")
        elif "&" in t:
            refs.append(len(params))
            params.append((t, n))
        else:
            params.append(f"{t} {n}")
    spaces = [("thread", "threadgroup", "device") + (("constant",) if re.match(r"\s*const\b", params[r][0]) else ())
              for r in refs]
    combos = list(itertools.product(*spaces))
    if len(combos) > 81:
        combos = [tuple("thread" for _ in refs)]
    body, pre = fn["body"], ""
    for t, n, d in fn.get("consts", []):  # __constant__ symbols, passed down from the kernel
        params.append(f"constant {t} (&{n}){d}" if d else f"constant {t}& {n}")
    if fn["shared"]:
        names = [n for _, _, n, _ in template_params(fn.get("tmpl"))]
        params.append(f"threadgroup __silly_sh_{fn['name']}{'<' + ', '.join(names) + '>' if names else ''}& __silly_sh")
        body = "{ " + "".join(f"threadgroup decltype(__silly_sh.{n})& {n} = __silly_sh.{n}; "
                              for _, n, _ in fn["shared"]) + body[1:]
        pre = shared_struct(fn)
    if fn["name"] in needs_builtins:
        params += BUILTIN_PARAMS
    tparams = ([fn["tmpl"]] if (fn.get("tmpl") or "").strip() else []) + tparams
    head = f"template <{', '.join(tparams)}> " if tparams else ""
    code = device_code(body, needs_builtins)
    out = pre
    for combo in combos:
        ps = list(params)
        for r, sp in zip(refs, combo):
            ps[r] = f"{sp} {ps[r][0]} {ps[r][1]}"
        out += f"{head}{fn['ret']} {fn['name']}({', '.join(ps)}) {code}\n"
    return out


def builtin_users(fns):
    """Helpers that read threadIdx & co., directly or through another helper."""
    need = {f["name"] for f in fns if any(uses(f["body"], b) for b in BUILTIN_NAMES)} | LIBRARY_BUILTIN_USERS
    changed = True
    while changed:
        changed = False
        for f in fns:
            if f["name"] not in need and any(call_re(g).search(f["body"]) for g in need):
                need.add(f["name"])
                changed = True
    return need


# name -> (Metal texture type, number of coordinate args); surfaces add the value first.
TEX_FNS = {"tex1Dfetch": ("texture_buffer", 1), "tex1D": ("texture1d", 1), "tex1DLayered": ("texture1d_array", 2),
           "tex2D": ("texture2d", 2), "tex2DLod": ("texture2d", 3), "tex2DLayered": ("texture2d_array", 3),
           "tex3D": ("texture3d", 3), "texCubemap": ("texturecube", 3), "texCubemapLayered": ("texturecube_array", 4)}
SURF_FNS = {f"surf{d}{op}": (t, n) for d, t, n in (("1D", "texture1d", 1), ("2D", "texture2d", 2), ("3D", "texture3d", 3),
                                                    ("2DLayered", "texture2d_array", 3)) for op in ("write", "read")}
TEX_CALL = re.compile(r"\b(" + "|".join(sorted({**TEX_FNS, **SURF_FNS}, key=len, reverse=True)) +
                      r")\s*(?:<\s*([^<>()]+?)\s*>)?\s*\(")


def texel(t):
    """Metal component type for a CUDA texel type (float4 -> float, uchar2 -> uint)."""
    base = re.sub(r"\d$", "", " ".join(t.split()))
    if base in ("float", "half", "double"):
        return "float"
    return "uint" if base.startswith(("u", "unsigned")) else "int"


def swizzle(t):
    m = re.search(r"([234])$", t.strip())
    return "xyzw"[:int(m.group(1)) if m else 1]


def value_type(expr, params, body):
    """Best guess at the C type of a surface write's value expression."""
    if m := re.match(r"\s*(?:make_(\w+)|\(\s*([\w ]+?)\s*\)|(\w+?[1-4]))\s*\(?", expr):  # make_T(..), (T)x, T(..)
        if t := m.group(1) or m.group(2) or (m.group(3) if re.match(r"\s*\w+\s*\(", expr) else None):
            return t
    if re.match(r"\s*-?\d+[uU]?\s*$", expr):
        return "unsigned int" if expr.strip()[-1] in "uU" else "int"
    m = re.match(r"\s*(\w+)\s*(\[)?", expr)
    if m:
        for t, n in params:
            if n == m.group(1):
                return t.replace("*", "").replace("const", "").strip() if m.group(2) else t
        if d := re.search(rf"\b(\w+)\s+{m.group(1)}\s*[=;\[]", body):
            return d.group(1)
    return "float"


def rewrite_textures(body, params):
    """tex2D<T>(t, x, y) & co. -> Metal sampling; returns (body, {param: Metal type})."""
    kinds, i = {}, 0
    while m := TEX_CALL.search(body, i):
        fn, targ = m.group(1), m.group(2)
        end = match(body, m.end() - 1, "(", ")")
        args = split_top(body[m.end():end - 1])
        surf = fn.startswith("surf")
        write = fn.endswith("write")
        obj = args[1] if write else args[0]
        if not re.fullmatch(r"\w+", obj or "") or obj not in [n for _, n in params]:
            die(f"{fn}: texture/surface objects must be kernel parameters used directly, got '{obj}'")
        mtype, ncoord = (SURF_FNS if surf else TEX_FNS)[fn]
        if write:
            t = targ or value_type(args[0], params, body)
            call = f"__silly_{fn}({obj}, {args[0]}, {', '.join(args[2:2 + ncoord])})"
        else:
            t = targ or die(f"{fn} needs its texel type, e.g. {fn}<float>(...)")
            coords = args[1:1 + ncoord]
            if surf:
                call = f"__silly_{fn}({obj}, {', '.join(coords)}, (int)sizeof({t}))"
            elif fn == "tex1Dfetch":
                call = f"__silly_{fn}({obj}, {', '.join(coords)})"
            else:
                call = f"__silly_{fn}({obj}, {obj}__s, {obj}__i, {', '.join(coords)})"
            call = f"(({t})({call}.{swizzle(t)}))"
        decl = f"{mtype}<{texel(t)}" + (", access::read_write>" if surf else ">")
        if kinds.setdefault(obj, decl) != decl:
            die(f"texture/surface '{obj}' is used as both {kinds[obj]} and {decl}")
        body = body[:m.start()] + call + body[end:]
        i = m.start() + len(call)
    return body, kinds


TEXTURE_TYPES = ("cudaTextureObject_t", "CUtexObject")
SURFACE_TYPES = ("cudaSurfaceObject_t", "CUsurfObject")


def host_kind(t):
    """How the runtime binds a kernel parameter of type t. Decided here, not by
    silly_kind_of<T>: CUtexObject/CUsurfObject are plain integer typedefs."""
    return ("silly_texture" if t in TEXTURE_TYPES else "silly_surface" if t in SURFACE_TYPES
            else f"silly_kind_of<{t}>()")


def host_arg(t, a):
    """A launch argument; driver texture/surface handles become the runtime handle they hold."""
    for types, handle in ((TEXTURE_TYPES, "cudaTextureObject_t"), (SURFACE_TYPES, "cudaSurfaceObject_t")):
        if t in types:
            return f"silly_arg::of<{handle}>(({handle})({a}))"
    return f"silly_arg::of<{t}>({a})"


def kernel_param(i, t, n, kinds):
    if t in TEXTURE_TYPES + SURFACE_TYPES:
        if n not in kinds:
            die(f"texture/surface parameter '{n}' must be read with tex*/surf* calls in the kernel itself")
        decl = f"{kinds[n]} {n} [[texture({i})]]"
        if t in TEXTURE_TYPES and not kinds[n].startswith("texture_buffer"):
            decl += f", sampler {n}__s [[sampler({i})]], constant __silly_texinfo& {n}__i [[buffer({i})]]"
        return decl
    if "*" in t:  # CUDA's 3-component vectors are tightly packed (12 bytes for float3); Metal's aren't
        return f"device {PACKED3.sub(r'packed_\1', t)} {n} [[buffer({i})]]"
    return f"constant {t}& {n} [[buffer({i})]]"


PACKED3 = re.compile(r"\b((?:u?char|u?short|u?int|half|float)3)\b")


def kernel_msl(name, params, body, consts, helpers, tdecls=""):
    body, kinds = rewrite_textures(body, params)
    args = [kernel_param(i, t, n, kinds) for i, (t, n) in enumerate(params)]
    prologue = ""
    for i, (t, n) in enumerate(params):  # CUDA params are mutable locals; Metal's are constant refs
        if "*" not in t and t not in TEXTURE_TYPES + SURFACE_TYPES and \
                re.search(rf"(?:\b{n}\s*(?:[-+*/%&|^]|<<|>>)?=(?!=)|\b{n}\s*(?:\+\+|--)|(?:\+\+|--)\s*{n}\b)", body):
            args[i] = args[i].replace(f"& {n} [[", f"& __arg_{n} [[")
            prologue += f"{t} {n} = __arg_{n};\n"
    for j, (t, n, dims) in enumerate(consts):
        idx = len(params) + j
        if dims:  # MSL can't put [[buffer]] on an array reference: pass a pointer, view it as the array.
            args.append(f"constant {t}* __c_{n} [[buffer({idx})]]")
            prologue += f"constant {t} (&{n}){dims} = *(constant {t} (*){dims})__c_{n};\n"
        else:
            args.append(f"constant {t}& {n} [[buffer({idx})]]")
    if "__silly_smem" in body and not EXTERN_SHARED.search(body):  # from the SharedMemory<T>() idiom
        body = "{ extern __shared__ int __silly_smem[];" + body[1:]
    ext = EXTERN_SHARED.findall(body)
    if len(ext) > 1:
        die(f"kernel '{name}': only one extern __shared__ array supported")
    if ext:
        t, n = ext[0]
        args.append(f"threadgroup {' '.join(t.split())}* {n} [[threadgroup(0)]]")
        body = EXTERN_SHARED.sub("", body)
    args += BUILTIN_ARGS
    body = rewrite_cub(body)
    body, shared = add_shared_args(body, helpers, "kernel")
    body = "{\n" + tdecls + prologue + shared + device_code(body, builtin_users(helpers))[1:]
    return f"kernel void {name}({', '.join(args)}) {body}\n"


def rewrite_cub(body):
    """cub::BlockReduce needs threadgroup storage and the thread index: hand both
    to its constructor (a default-constructed one gets kernel-scope storage)."""
    for m in CUB_ALIAS.finditer(body):
        a = m.group(1) or m.group(2)
        body = re.sub(rf"\b{a}\s*\(\s*(\w+)\s*\)", rf"{a}(\1, threadIdx, blockDim)", body)
        if re.search(rf"\b{a}\s*\(\s*\)", body):
            decl = m.group(0)
            body = body.replace(decl, f"{decl} threadgroup typename {a}::TempStorage __silly_{a}_tmp;", 1)
            body = re.sub(rf"\b{a}\s*\(\s*\)", f"{a}(__silly_{a}_tmp, threadIdx, blockDim)", body)
    return body


def fnv1a(text):
    h = 0x811c9dc5
    for b in text.encode():
        h = ((h ^ b) * 0x01000193) & 0xffffffff
    return h


def c_string(lit):
    """Value of adjacent C string literals ("a" "b"), or None if not literals."""
    parts = re.findall(r'"((?:\\.|[^"\\])*)"', lit)
    if not parts or re.sub(r'"(?:\\.|[^"\\])*"', "", lit).strip():
        return None
    import ast
    return "".join(ast.literal_eval(f'"{p}"') for p in parts)


def rewrite_io(body, fmts, where, fn, line):
    """printf -> a record in the status buffer (printed by the host at the next
    sync); assert -> the same plus the flag the host turns into cudaErrorAssert."""
    for word in ("printf", "assert"):
        pat, i = re.compile(rf"(?<![\w.]){word}\s*\("), 0
        while m := pat.search(body, i):
            end = match(body, m.end() - 1, "(", ")")
            inner = body[m.end():end - 1]
            at = line + body.count("\n", 0, m.start())
            if word == "printf":
                args = split_top(inner)
                fmt = c_string(args[0]) if args else None
                if fmt is None:
                    die(f"{where}:{at}: device printf needs a string literal format")
                rest = args[1:]
            else:
                cond = " ".join(inner.split())
                fmt = (f"{os.path.basename(where)}:{at}: {fn}: block: [%u,%u,%u], thread: [%u,%u,%u] "
                       f"Assertion `{cond.replace('%', '%%')}` failed.\n")
                rest = ["blockIdx.x", "blockIdx.y", "blockIdx.z", "threadIdx.x", "threadIdx.y", "threadIdx.z"]
            fid = fnv1a(fmt)
            fmts[fid] = fmt
            call = f"__silly_printf(__silly_status, {fid}u{''.join(', ' + a for a in rest)})"
            if word == "assert":
                call = f"(({inner}) ? (void)0 : __silly_assert(__silly_status, {fid}u{''.join(', ' + a for a in rest)}))"
            body = body[:m.start()] + call + body[end:]
            i = m.start() + len(call)
    return body


COMMENT_OR_LIT = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*.*?\*/', re.S)


def strip_comments(src):
    """Comments become spaces (newlines kept), so parameter lists and declarations
    with comments inside them parse like any other."""
    return COMMENT_OR_LIT.sub(lambda m: m.group(0) if m.group(0)[0] in "\"'" else same_lines(m.group(0), " "), src)


IF_LINE = re.compile(r"[ \t]*#[ \t]*(if|ifdef|ifndef|elif|else|endif)\b(.*)")


def resolve_if01(src):
    """Drop the dead branch of `#if 0` / `#if 1` blocks (other conditionals are left
    to the compilers): samples keep alternative versions of device code this way."""
    out, stack = [], []  # stack: None (unknown condition) or [keeping now, branch taken yet]
    for line in src.split("\n"):
        m = IF_LINE.match(line)
        live = all(st is None or st[0] for st in stack)
        if m and m.group(1) == "if" and m.group(2).strip() in ("0", "1"):
            take = m.group(2).strip() == "1"
            stack.append([take, take])
            out.append("")
            continue
        if m and m.group(1) in ("if", "ifdef", "ifndef"):
            stack.append(None)
        elif m and stack and stack[-1] is not None:
            st = stack[-1]
            if m.group(1) == "endif":
                stack.pop()
            elif m.group(1) == "else":
                st[0], st[1] = not st[1], True
            else:  # #elif after a literal #if
                cond = m.group(2).strip()
                if st[1]:  # an earlier branch was taken: the rest is dead
                    st[0] = False
                elif cond in ("0", "1"):
                    st[0] = st[1] = cond == "1"
                else:  # nothing taken yet: the real preprocessor decides, from here to #endif
                    stack[-1] = None
                    out.append(f"#if {cond}" if all(x is None or x[0] for x in stack[:-1]) else "")
                    continue
            out.append("")
            continue
        elif m and m.group(1) == "endif" and stack:
            stack.pop()
        out.append(line if live else "")
    return "\n".join(out)


TYPE_START = re.compile(r"^[ \t]*(?:template\s*<[^;{}]*>\s*)?(?:typedef\b|using\s+\w+\s*=|(?:struct|class|union|enum)\b)", re.M)
FIELD_PTR = re.compile(r"((?:^|[{;])[ \t]*)((?:const\s+)?(?!return\b)[A-Za-z_][\w:]*(?:<[^;()]*>)?\s*\*)", re.M)


def file_types(src):
    """File-scope typedefs, usings, structs, classes, unions and enums, in source
    order: [(names they declare, text, start offset)]."""
    depth, d = [], 0  # depth[i]: brace/paren depth before src[i]
    for i, c in code_chars(src):
        depth += [d] * (i + 1 - len(depth))  # also covers skipped literal characters
        d += (c in "{(") - (c in "})")
    depth += [d] * (len(src) + 1 - len(depth))
    out = []
    for m in TYPE_START.finditer(src):
        if depth[m.start()]:
            continue
        j, d = m.start(), 0
        for j, c in code_chars(src, m.start()):  # to the ';' that ends it at depth 0
            d += (c in "{(") - (c in "})")
            if c == ";" and d == 0:
                break
        else:
            continue
        text = src[m.start():j + 1]
        head = re.sub(r"\{.*\}", "{}", re.sub(r"^\s*template\s*<[^;{}]*>", "", text), flags=re.S)  # names: outside braces
        if re.match(r"\s*(?:template\s*<[^;{}]*>\s*)?(?:struct|class|union|enum)\b[^{]*;", text):
            continue  # forward declaration
        names = set(re.findall(r"(?:struct|class|union|enum(?:\s+class)?)\s+(\w+)", head))
        names |= set(re.findall(r"using\s+(\w+)\s*=", head))
        if head.lstrip().startswith("typedef"):
            names |= set(re.findall(r"(\w+)\s*(?:\[[^\]]*\]\s*)*[;,]", head))
            names |= set(re.findall(r"\(\s*\*\s*(\w+)\s*\)", head))
        if names:
            out.append((names, text, m.start()))
    return out


METHOD = re.compile(r"(?<![\w:~])(\w+|operator\s*(?:\(\s*\)|[^\s(]+))\s*\(")


def address_space_methods(text):
    """CUDA methods work on objects anywhere; a Metal method's `this` has one address
    space. Each method body inside the struct gets device and threadgroup copies (and
    constant for const methods) next to the default thread one."""
    b0 = text.find("{")
    if b0 < 0:
        return text
    name = re.search(r"(?:struct|class|union)\s+(\w+)", text[:b0])
    out, i, depth = text[:b0 + 1], b0 + 1, 0
    while i < len(text):
        m = METHOD.search(text, i)
        if not m:
            break
        # depth relative to the struct body for the text we skip over
        for _, c in code_chars(text[i:m.start()]):
            depth += (c in "{") - (c in "}")
        out += text[i:m.start()]
        i = m.start()
        if depth != 0 or m.group(1) in ("if", "for", "while", "switch", "return", "sizeof"):
            out += text[i:m.end()]
            i = m.end()
            continue
        if name and m.group(1) in (name.group(1), "~" + name.group(1)):  # constructor: skip it whole
            pend = match(text, m.end() - 1, "(", ")")
            semi, brace = text.find(";", pend), text.find("{", pend)
            end = semi + 1 if brace < 0 or 0 <= semi < brace else match(text, brace, "{", "}")
            out += text[i:end]
            i = end
            continue
        pend = match(text, m.end() - 1, "(", ")")
        tail = re.match(r"\s*(const\b)?\s*(?:noexcept\s*)?\{", text[pend:])
        if not tail:  # a declaration or a member initializer, not a method body
            out += text[i:pend]
            i = pend
            continue
        bstart = pend + tail.end() - 1
        bend = match(text, bstart, "{", "}")
        # the method's return type and qualifiers: from the end of the previous member
        start = max(out.rfind(";"), out.rfind("}"), out.rfind("{"), out.rfind(":") if out.rstrip().endswith(":") else -1) + 1
        decl = out[start:] + text[i:pend]
        if re.search(r"\bstatic\b", decl):
            out += text[i:bend]
        else:
            const = " const" if tail.group(1) else ""
            body = text[pend:bend]
            body_nc = body[len(tail.group(0)) - 1:] if tail.group(1) else body.lstrip()
            copies = [f"{text[i:pend]}{const} {sp} {body_nc}" for sp in ("device", "threadgroup")]
            if const:
                copies.append(f"{text[i:pend]} const constant {body_nc}")
            out += text[i:bend] + "".join(f"\n{decl[:len(decl) - (pend - i)].strip()} {c}" for c in copies)
        i = bend
    return out + text[i:]


def device_types(src, device_text):
    """MSL for the file-scope types device code uses (directly or through other
    such types). Data-member and typedef'd pointers get the device address space."""
    decls, used, chosen = file_types(src), device_text, set()
    changed = True
    while changed:
        changed = False
        for k, (names, text, _) in enumerate(decls):
            if k not in chosen and any(re.search(rf"\b{n}\b", used) for n in names):
                chosen.add(k)
                used += "\n" + text
                changed = True
    # Metal reserves 8/16-wide vector names (uint8, float16...): user types by those
    # names are renamed in device code (the macro starts after Metal's headers).
    msl = "".join(f"#define {n} __silly_{n}\n" for k in sorted(chosen) for n in sorted(decls[k][0])
                  if re.fullmatch(r"(?:u?char|u?short|u?int|u?long|half|float|bool|bfloat)(?:8|16)", n))
    for k in sorted(chosen):
        text = decls[k][1]
        text = re.sub(r"^(\s*typedef\s+)((?:const\s+)?[\w:]+\s*\*)", r"\1device \2", text)
        if True:  # pointer data members (lines without a '(' are not methods)
            text = "\n".join(FIELD_PTR.sub(r"\1device \2", ln) if "(" not in ln and "device" not in ln else ln
                             for ln in text.split("\n"))
        if re.match(r"\s*(?:template\s*<[^;{}]*>\s*)?(?:typedef\s+)?(?:struct|class|union)\b", text):
            text = address_space_methods(text)
        msl += text + "\n"
    return msl


INCLUDE_DIRS = []  # -I directories (set by sillynvcc): their headers' device code is translated too
ANY_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*(?:"([^"]+)"|<([^>]+)>)[^\n]*$', re.M)


def find_header(name, path, quoted):
    dirs = ([os.path.dirname(os.path.abspath(path))] if quoted else []) + INCLUDE_DIRS
    return next((os.path.join(d, name) for d in dirs if os.path.isfile(os.path.join(d, name))), None)


def inline_kernel_headers(src, path, seen=None):
    """Splice in #includes (next to the source, or in -I directories) that define
    kernels or device functions, so they get translated. #line markers keep
    compiler messages pointing at the right file and line."""
    seen = seen if seen is not None else {os.path.abspath(path)}

    def splice(m):
        inc = find_header(m.group(1) or m.group(2), path, m.group(1) is not None)
        if not inc:
            return m.group(0)
        with open(inc) as f:
            text = f.read()
        if "__global__" not in text and "__device__" not in text:
            return m.group(0)
        full = os.path.abspath(inc)
        if full in seen:  # include once
            return ""
        seen.add(full)
        text = inline_kernel_headers(text, full, seen)
        after = src.count("\n", 0, m.start()) + 2
        return f"#line 1 {json.dumps(full)}\n{text}\n#line {after} {json.dumps(os.path.abspath(path))}"

    return ANY_INCLUDE.sub(splice, src)


def local_header_text(src, path, seen=None):
    """Text of quoted headers next to the source that stay #includes: their
    file-scope types can be used by device code too."""
    seen = seen if seen is not None else set()
    out = ""
    for name in INCLUDE.findall(src):
        inc = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(path)), name))
        if inc in seen or not os.path.isfile(inc):
            continue
        seen.add(inc)
        with open(inc) as f:
            text = resolve_if01(strip_comments(f.read()))
        out += local_header_text(text, inc, seen) + "\n" + text
    return out


def local_header_defines(src, path, seen=None):
    """#defines from quoted headers next to the source that stay #includes (no kernels in
    them): device code uses their macros too, and Metal compiles without those headers."""
    seen = seen if seen is not None else set()
    out = []
    for name in INCLUDE.findall(src):
        inc = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(path)), name))
        if inc in seen or not os.path.isfile(inc):
            continue
        seen.add(inc)
        with open(inc) as f:
            text = f.read()
        out += local_header_defines(text, inc, seen) + DEFINE.findall(text)
    return out


def template_params(text):
    """'int BLOCK, typename T = float' -> [(kind, type, name, default)]."""
    out = []
    for p in split_top(text or ""):
        p, _, default = p.partition("=")
        p = p.strip()
        if m := re.match(r"(?:typename|class)\s+(\w+)$", p):
            out.append(("type", None, m.group(1), default.strip() or None))
        else:
            t, n = parse_param(p)
            out.append(("value", t, n, default.strip() or None))
    return out


def instantiate(tparams, args_text, name):
    """Bind template args: returns (prologue declaring them, {type param: arg})."""
    args = split_top(args_text)
    prologue, types = "", {}
    for k, (kind, t, n, default) in enumerate(tparams):
        a = args[k] if k < len(args) else default
        if a is None:
            die(f"kernel '{name}': missing template argument '{n}' (template args must be explicit)")
        if kind == "type":
            prologue += f"typedef {a} {n};\n"
            types[n] = a
        else:
            prologue += f"constexpr {t} {n} = ({a});\n"
    return prologue, types


TEMPLATE_HEAD = re.compile(r"template\s*<([^<>]*(?:<[^<>]*>[^<>]*)*)>")


def host_template_args(src, pos, args, depth=0):
    """Concrete versions of a launch's template args `args` at `pos`. If they name
    the params of the host function template enclosing the launch, each
    instantiation of that template found in the source (explicit instantiation,
    or a call / use with explicit <args>) gives one concrete version."""
    for t in reversed([t for t in TEMPLATE_HEAD.finditer(src, 0, pos)]):
        names = [n for _, _, n, _ in template_params(t.group(1))]
        if not any(re.search(rf"\b{n}\b", args) for n in names):
            continue
        p = src.find("(", t.end())
        if p < 0 or p > pos:
            continue
        head = src[t.end():p]
        b = src.find("{", match(src, p, "(", ")"))
        if b < 0 or b > pos or match(src, b, "{", "}") < pos:
            continue  # not the template enclosing the launch
        owner = re.search(r"(\w+)\s*(?:<[^<>]*>)?\s*::", head) if "::" in head else None
        fname = owner.group(1) if owner else (re.findall(r"(\w+)\s*$", head) or [""])[0]
        out = []
        for u in re.finditer(rf"\b{fname}\s*<([^<>;{{}}]*)>", src):
            if t.start() <= u.start() < b or depth > 4:
                continue  # the template's own header (its <T> spelling)
            # a use inside another host template resolves through that one's instantiations
            for concrete in host_template_args(src, u.start(), " ".join(u.group(1).split()), depth + 1):
                vals = split_top(concrete)
                if len(vals) < len(names):
                    continue
                c = args
                for n, v in zip(names, vals):
                    c = re.sub(rf"\b{n}\b", v.strip(), c)
                out.append(" ".join(c.split()))
        return list(dict.fromkeys(out))
    return [args]


def translate(src, path="input.cu", info=None):
    """Return (host C++ source, {kernel name: MSL source}). `info`, if given, gets
    each kernel's (params, used __constant__ symbols) and the printf formats."""
    src = resolve_if01(strip_comments(inline_kernel_headers(src, path)))
    # The SharedMemory<T>() idiom (a struct wrapping extern __shared__, which Metal can't
    # declare in a method) becomes the kernel's own dynamic shared array.
    src = re.sub(r"\bSharedMemory\s*<([^<>]+)>\s*\(\s*\)", r"((threadgroup \1*)__silly_smem)", src)
    consts = [(" ".join(t.split()), n, d) for t, n, d in CONSTANT.findall(src)]
    src, helpers = take_device_fns(src)
    fmts = {}  # printf/assert format id -> string
    for f in helpers:
        f["orig"], f["name"] = f["name"], rename_helper(f["name"])
    for f in helpers:
        f["body"] = rename_calls(rewrite_io(f["body"], fmts, path, f["orig"], f["line"]), helpers)
        take_helper_shared(f)
    for f in helpers:
        add_shared_args(f["body"], helpers, f"__device__ '{f['orig']}'")
    for f in helpers:  # __constant__ symbols each helper reads, directly or through helpers it calls
        f["consts"] = [c for c in consts if uses(f["body"], c[1])]
    changed = True
    while changed:
        changed = False
        for f in helpers:
            for g in helpers:
                if g is not f and call_re(g["name"]).search(f["body"]):
                    new = [c for c in g["consts"] if c not in f["consts"]]
                    if new:
                        f["consts"] = [c for c in consts if c in f["consts"] or c in new]
                        changed = True
    for f in helpers:
        f["body"] = add_const_args(f["body"], helpers)
    needs = builtin_users(helpers)
    # Template kernels: one Metal kernel per distinct set of args the host launches with.
    # Launches inside host templates (k<T><<<...>>>) use the template's instantiations.
    instances = {}  # (name, args text) -> instance name
    for m in LAUNCH.finditer(src):
        if m.group(2) is not None:
            for concrete in host_template_args(src, m.start(), " ".join(m.group(2).split())):
                key = (m.group(1), concrete)
                instances.setdefault(key, f"{key[0]}__{sum(k[0] == key[0] for k in instances)}")
    device_text = "\n".join(f"{f['ret']} {' '.join(f['params'])} {f['body']}" for f in helpers)
    for m in KERNEL.finditer(src):
        pend = match(src, m.end() - 1, "(", ")")
        if src[pend:].lstrip().startswith("{"):
            bstart = src.index("{", pend)
            device_text += "\n" + src[m.end():match(src, bstart, "{", "}")]
    shared_msl = "".join(m + "\n" for m in local_header_defines(src, path) + DEFINE.findall(src))
    if re.search(r"#\s*include\s*[<\"]math_constants\.h[>\"]", src):  # device code uses its constants too
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "include", "math_constants.h")) as f:
            shared_msl = "".join(m + "\n" for m in DEFINE.findall(f.read())) + shared_msl
    shared_msl += "".join(m + "\n" for m in NS_LINE.findall(src))
    shared_msl += "".join(f"constant constexpr {t} {n} = {v};\n"
                          for t, n, v in FILE_CONST.findall(local_header_text(src, path) + "\n" + src))
    device_text += "\n" + "\n".join(args for _, args in instances)  # types only template args name
    device_text += "\n" + "\n".join(t for t, _, _ in consts)  # __constant__ struct types
    shared_msl += device_types(local_header_text(src, path) + "\n" + src, device_text)
    helpers_msl = shared_msl + "".join(device_fn_msl(f, needs) for f in helpers)

    ktemplates = {}  # template kernel -> (template param text, raw params, used consts)
    kdefaults = {}  # kernel or instance -> default argument texts (None: no default)

    kernels, msl, host, i = {}, {}, "", 0  # kernels: launch name -> (params, used consts)
    while m := KERNEL.search(src, i):
        name = m.group(2)
        pend = match(src, m.end() - 1, "(", ")")
        if src[pend:].lstrip().startswith(";"):  # forward declaration: the definition comes later
            end = src.index(";", pend) + 1
            host += src[i:m.start()] + same_lines(src[m.start():end], f"/*__silly_proto_{name}*/")
            i = end
            continue
        if not src[pend:].lstrip().startswith("{"):
            die(f"kernel '{name}': cannot find its body")
        raw_params = split_params(src[m.end():pend - 1])
        bstart = src.index("{", pend)
        bend = match(src, bstart, "{", "}")
        body = rename_calls(rewrite_io(src[bstart:bend], fmts, path, name, src.count("\n", 0, bstart) + 1), helpers)
        body = add_const_args(body, helpers)  # helpers reading __constant__ get them passed
        used = [c for c in consts if uses(body, c[1])]
        if m.group(1) is None:
            variants = [(name, "", {})]
        else:
            tparams = template_params(m.group(1))
            variants = [(inst, *instantiate(tparams, args, name)) for (n, args), inst in instances.items() if n == name]
            ktemplates[name] = (m.group(1), raw_params, used)
        decls = []
        for inst, tdecls, types in variants:
            params = []
            for p in raw_params:
                for tn, ta in types.items():
                    p = re.sub(rf"\b{tn}\b", ta, p)
                params.append(parse_param(p))
            kernels[inst] = (params, used)
            kdefaults[inst] = [param_default(p) for p in raw_params]
            # Metal's long is 64-bit and it has no long long
            msl[inst] = re.sub(r"\blong\s+long\b", "long",
                               PRELUDE + helpers_msl + kernel_msl(inst, params, body, used, helpers, tdecls))
            # One line (JSON escapes are valid C++ here) so line numbers survive. Param
            # sizes and symbols let cudaLaunchKernel((void*)k, ...) pack void** args.
            ps = ", ".join(f"{{sizeof({t}), {host_kind(t)}}}" for t, _ in params)
            ss = ", ".join(f"silly_arg::sym({n})" for _, n, _ in used)
            pre = (f"static const silly_param __silly_p_{inst}[] = {{{ps}}}; " if params else "") + \
                  (f"static const silly_arg __silly_s_{inst}[] = {{{ss}}}; " if used else "")
            # The kernel's name stays a host function (so it overloads like CUDA's and
            # (void*)name works); the registry maps it to the Metal kernel.
            types = ", ".join(t for t, _ in params)
            decls.append(f'{pre}static silly_kernel __silly_k_{inst} = {{{json.dumps(msl[inst], ensure_ascii=False)}, '
                         f'"{inst}", SILLY_LIB({inst}), __silly_fmts, __silly_nfmts, '
                         f'{f"__silly_p_{inst}" if params else "nullptr"}, {len(params)}, '
                         f'{f"__silly_s_{inst}" if used else "nullptr"}, {len(used)}}}; '
                         f'static void {inst}({types}) {{}} '
                         f'static const bool __silly_r_{inst} = silly_register(&__silly_k_{inst}, '
                         f'(const void*)(void (*)({types}))&{inst});')
        if m.group(1) is not None:  # host picks the instance at compile time: __silly_kt_k<args>()
            decls.append(f"template <{m.group(1)}> silly_kernel& __silly_kt_{name}();")
            decls += [f"template <> inline silly_kernel& __silly_kt_{name}<{args}>() {{ return __silly_k_{inst}; }}"
                      for (n, args), inst in instances.items() if n == name]
        marker = f"/*__silly_proto_{name}*/"
        if marker in host:  # declared earlier: the handles go there, before any launch
            host = host.replace(marker, " ".join(decls), 1).replace(marker, "")
            decls = []
        host += src[i:m.start()] + same_lines(src[m.start():bend], " ".join(decls))
        i = bend
    host += src[i:]

    out, i = "", 0
    while m := LAUNCH.search(host, i):
        name = m.group(1)
        kernel_ref = None
        if m.group(2) is not None:
            targs = " ".join(m.group(2).split())
            if (name, targs) in instances:
                name = instances[(name, targs)]
            elif name in ktemplates:  # dependent args (inside a host template)
                ttext, raw, used = ktemplates[name]
                _, types = instantiate(template_params(ttext), targs, name)
                ps = []
                for p in raw:
                    for tn, ta in types.items():
                        p = re.sub(rf"\b{tn}\b", ta, p)
                    ps.append(parse_param(p))
                kernel_ref, dep = f"__silly_kt_{name}<{targs}>()", (ps, used)
                kdefaults[kernel_ref] = [param_default(p) for p in raw]
        if name not in kernels and not kernel_ref:
            die(f"launch of unknown kernel '{m.group(1)}'" + (" (template kernels need explicit <args>)"
                                                            if any(k.startswith(name + "__") for k in kernels) else ""))
        cfg_end = host.index(">>>", m.end())
        cfg = split_top(host[m.end():cfg_end])  # grid, block[, shared bytes[, stream]]
        astart = host.index("(", cfg_end)
        aend = match(host, astart, "(", ")")
        args = split_top(host[astart + 1:aend - 1])
        params, used = dep if kernel_ref else kernels[name]
        defaults = kdefaults.get(kernel_ref or name, [])
        if len(args) < len(params) and all(d is not None for d in defaults[len(args):]):
            args += defaults[len(args):]  # default arguments
        if len(args) != len(params):
            die(f"kernel '{name}' takes {len(params)} args, launched with {len(args)}")
        packed = [host_arg(t, a) for (t, _), a in zip(params, args)]
        packed += [f"silly_arg::sym({n})" for _, n, _ in used]
        smem = f"(size_t)({cfg[2]})" if len(cfg) > 2 else "0"
        stream = f"(cudaStream_t)({cfg[3]})" if len(cfg) > 3 else "0"
        kref = kernel_ref or f"__silly_k_{name}"
        call = f"silly_launch({kref}, dim3({cfg[0]}), dim3({cfg[1]}), {smem}, {stream}, {{{', '.join(packed)}}})"
        out += host[i:m.start()] + same_lines(host[m.start():aend], call)
        i = aend
    if info is not None:
        info.update(kernels=kernels, fmts=fmts)
    table = "".join(f"{{{k}u, {json.dumps(v, ensure_ascii=False)}}}, " for k, v in fmts.items())
    header = ('#include "cuda_runtime.h"\n'
              + (f"static const silly_format __silly_fmts[] = {{{table}}};\n" if fmts else
                 "static const silly_format* const __silly_fmts = nullptr;\n")
              + f"static const int __silly_nfmts = {len(fmts)};\n"
              + f"#line 1 {json.dumps(os.path.abspath(path))}\n")
    return header + out + host[i:], msl


def build_metallibs(msl, where):
    """Compile each kernel to a .metallib now: device errors become build errors
    (like nvcc) and launches skip the MSL front end. Returns {name: bytes}, or
    None without a Metal toolchain (kernels then compile at first launch)."""
    if not msl:
        return {}
    metal = os.environ.get("SILLYCC_METAL", "").split() or ["xcrun", "metal"]
    # `xcrun -f metal` finds a shim even when the toolchain component is missing
    # (e.g. right after an Xcode update), so probe by compiling nothing.
    probe = subprocess.run(metal + ["-x", "metal", "-fsyntax-only", "-"], input="", capture_output=True, text=True)
    if probe.returncode:
        why = (probe.stderr.strip().splitlines() or ["not found"])[-1]
        print(f"sillycc: warning: no working Metal compiler ({why}); {os.path.basename(where)} kernels compile at"
              " first launch. Set SILLYCC_METAL to a metal binary to compile them now.", file=sys.stderr)
        return None
    with tempfile.TemporaryDirectory(prefix="sillycc-") as tmp:
        procs = {}
        for name, src in msl.items():
            base = os.path.join(tmp, name)
            with open(base + ".metal", "w") as f:
                f.write(src)
            procs[name] = subprocess.Popen(metal + [base + ".metal", "-o", base + ".metallib"],
                                           stderr=subprocess.PIPE, text=True)
        libs, failed = {}, False
        for name, p in procs.items():
            _, err = p.communicate()
            if p.returncode and "'double' is not supported in Metal" in err:
                # nvcc would build it; it just can't run here. Keep the build going so the
                # program can check the device and skip it; launching it fails at run time.
                print(f"{where}: warning: kernel '{name}' uses double precision, which Apple GPUs lack;"
                      " launching it will fail", file=sys.stderr)
            elif p.returncode:
                failed = True
                print(f"{where}: error: kernel '{name}' failed to compile for Metal:\n{err}", file=sys.stderr)
            else:
                with open(os.path.join(tmp, name + ".metallib"), "rb") as f:
                    libs[name] = f.read()
    if failed:
        sys.exit(1)
    return libs


def embed(host, libs, names):
    """Put the compiled libraries (or none) in front of the translated host code.
    Kernels without one compile from their Metal source at first launch."""
    first, rest = host.split("\n", 1)
    if not libs:
        return f"{first}\n#define SILLY_LIB(n) nullptr, 0\n{rest}"
    arrays = "".join(f"static const unsigned char __silly_lib_{n}[] = {{{','.join(map(str, libs[n]))}}};\n"
                     if n in libs else f"static const unsigned char* const __silly_lib_{n} = nullptr;\n"
                     for n in names)
    return f"{first}\n{arrays}#define SILLY_LIB(n) __silly_lib_##n, sizeof(__silly_lib_##n)\n{rest}"


def compile_cu(src, path):
    """Full .cu -> host C++ pipeline used by sillynvcc and CMake."""
    host, msl = translate(src, path)
    return embed(host, build_metallibs(msl, path), msl)


SCALAR_SIZES = {1: "char signed_char unsigned_char uchar bool int8_t uint8_t",
                2: "short unsigned_short ushort half __half int16_t uint16_t",
                4: "int unsigned unsigned_int uint float int32_t uint32_t",
                8: "long unsigned_long long_long unsigned_long_long size_t ptrdiff_t double int64_t uint64_t CUdeviceptr"}
SCALAR_SIZES = {name: size for size, names in SCALAR_SIZES.items() for name in names.split()}


def param_layout(t):
    """(size, alignment, kind) of a kernel parameter, as the host packs it."""
    if t in TEXTURE_TYPES:
        return 8, 8, "texture"
    if t in SURFACE_TYPES:
        return 8, 8, "surface"
    if "*" in t:
        return 8, 8, "pointer"
    base = "_".join(w for w in t.split() if w not in ("const", "volatile"))
    if base in SCALAR_SIZES:
        return SCALAR_SIZES[base], SCALAR_SIZES[base], "value"
    m = re.fullmatch(r"(\w+?)([1234])", base)
    elem = {"char": 1, "uchar": 1, "short": 2, "ushort": 2, "half": 2, "int": 4, "uint": 4, "float": 4,
            "long": 8, "ulong": 8, "longlong": 8, "ulonglong": 8, "double": 8}.get(m.group(1)) if m else None
    if not elem:
        die(f"cannot lay out kernel parameter type '{t}' for a module (use scalars, vectors or pointers)")
    n = int(m.group(2))
    return n * elem, elem if n == 3 else min(n * elem, 16), "value"


def module(src, path):
    """Driver-API module (what nvcc -fatbin/-cubin/-ptx would produce): each
    kernel's Metal source, its precompiled library and its parameter layout."""
    import base64
    info = {}
    _, msl = translate(src, path, info)
    libs = build_metallibs(msl, path) or {}
    kernels = {}
    for name, (params, used) in info["kernels"].items():
        if used:
            die(f"kernel '{name}': __constant__ symbols are not supported in driver-API modules")
        kernels[name] = dict(msl=msl[name], lib=base64.b64encode(libs[name]).decode() if name in libs else None,
                             params=[dict(zip(("size", "align", "kind"), param_layout(t))) for t, _ in params])
    fmts = {str(k): v for k, v in info["fmts"].items()}
    return "SILLYMOD1\n" + json.dumps(dict(kernels=kernels, formats=fmts), ensure_ascii=False)


if __name__ == "__main__":
    args = sys.argv[1:]
    as_module = args[:1] == ["--module"]
    args = args[1:] if as_module else args
    if len(args) != 3 or args[1] != "-o":
        die("usage: sillycc.py [--module] input.cu -o output")
    with open(args[0]) as f:
        out = (module if as_module else compile_cu)(f.read(), args[0])
    with open(args[2], "w") as f:
        f.write(out)
