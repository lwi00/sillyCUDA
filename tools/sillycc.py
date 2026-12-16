#!/usr/bin/env python3
"""sillycc: turn a .cu file into host C++ that runs its kernels on Metal.

__global__ kernels (plus the __device__ helpers they share) become MSL source
embedded in the host file; launches `k<<<grid, block, smem, stream>>>(args)`
become silly_launch(...) calls.

Supported on the device side: __device__ helpers, static and extern __shared__
memory, __syncthreads/__syncwarp, warp shuffles, int/uint/float atomics,
__constant__ symbols (cudaMemcpyToSymbol), common float math intrinsics.

ponytail: brace/regex matching, not a real C++ parser. Template kernels need
explicit <args> at launch; no
__constant__ inside __device__ helpers, no forward-declared kernels, one
extern __shared__ array per kernel. Swap in libclang when these bite.
"""
import json
import os
import re
import subprocess
import sys
import tempfile

BUILTIN_NAMES = ("threadIdx", "blockIdx", "blockDim", "gridDim")
BUILTIN_ATTRS = ("thread_position_in_threadgroup", "threadgroup_position_in_grid",
                 "threads_per_threadgroup", "threadgroups_per_grid")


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


MATH = {f"{f}f": f for f in "sqrt rsqrt exp exp2 log log2 log10 pow sin cos tan tanh atan2 floor ceil round trunc fabs fmin fmax fmod".split()}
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
    "",
])

QUALS = r"(?:__host__|__device__|__forceinline__|__noinline__|inline|static)"
DEVFN = re.compile(rf"((?:\b{QUALS}\s+)+)([\w\s*&:]*?)\b(\w+)\s*\(")
LAUNCH_BOUNDS = r"__launch_bounds__\s*\([^)]*\)\s*"
KERNEL = re.compile(r'(?:template\s*<([^<>]*)>\s*)?(?:(?:static|inline|extern\s+"C")\s+)*__global__\s+'
                    rf'(?:(?:static|inline|{LAUNCH_BOUNDS})\s*)*void\s+(?:{LAUNCH_BOUNDS})?(\w+)\s*\(')
LAUNCH = re.compile(r"(\w+)\s*(?:<([^<>]*)>)?\s*<<<")
INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*"([^"]+)"[^\n]*$', re.M)
CONSTANT = re.compile(r"__constant__\s+([\w\s]+?)\s+(\w+)\s*((?:\[[^\]]*\])*)\s*(?:=[^;]*)?;")
EXTERN_SHARED = re.compile(r"extern\s+__shared__\s+(?:__align__\(\d+\)\s*)?([\w\s]+?)\s+(\w+)\s*\[\s*\]\s*;")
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


def match(s, i, open_, close):
    """s[i] is open_; return the index just past its matching close."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == open_:
            depth += 1
        elif s[j] == close:
            depth -= 1
            if depth == 0:
                return j + 1
    die(f"unbalanced '{open_}'")


def split_top(s):
    """Split on commas not nested in brackets."""
    parts, depth, cur = [], 0, ""
    for c in s:
        depth += c in "([{"
        depth -= c in ")]}"
        if c == "," and depth == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += c
    if cur.strip():
        parts.append(cur.strip())
    return parts


def parse_param(p):
    m = re.match(r"(.*?)(\w+)$", p.replace("__restrict__", "").strip(), re.S)
    if not m or not m.group(1).strip():
        die(f"cannot parse parameter '{p}'")
    return " ".join(m.group(1).split()), m.group(2)  # (type, name)


def uses(body, name):
    return re.search(rf"\b{name}\b", body) is not None


def add_builtin_args(body, fns):
    """Calls to helpers that read threadIdx & co. get the builtins appended."""
    for f in fns:
        pat, i = re.compile(rf"\b{f}\s*\("), 0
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
    """Strip __device__ helpers from host source; return (host, [fn dicts])."""
    fns, host, i = [], "", 0
    while m := DEVFN.search(src, i):
        if "__device__" not in m.group(1):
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
        fns.append(dict(ret=m.group(2).strip(), name=m.group(3), params=split_top(src[m.end():pend - 1]),
                        body=src[bstart:bend]))
        keep_on_host = "__host__" in m.group(1)
        host += src[i:bend] if keep_on_host else src[i:m.start()] + same_lines(src[m.start():bend], "")
        i = bend
    return host + src[i:], fns


def device_fn_msl(fn, needs_builtins):
    # Pointer params become template params so one helper works on device,
    # threadgroup and constant memory; references are thread-local.
    tparams, params = [], []
    for p in fn["params"]:
        t, n = parse_param(p)
        if "*" in t:
            tparams.append(f"typename __P{len(tparams)}")
            params.append(f"__P{len(tparams) - 1} {n}")
        elif "&" in t:
            params.append(f"thread {t} {n}")
        else:
            params.append(f"{t} {n}")
    if fn["name"] in needs_builtins:
        params += [f"uint3 {b}" for b in BUILTIN_NAMES]
    head = f"template <{', '.join(tparams)}> " if tparams else ""
    return f"{head}{fn['ret']} {fn['name']}({', '.join(params)}) {device_code(fn['body'], needs_builtins)}\n"


def builtin_users(fns):
    """Helpers that read threadIdx & co., directly or through another helper."""
    need = {f["name"] for f in fns if any(uses(f["body"], b) for b in BUILTIN_NAMES)}
    changed = True
    while changed:
        changed = False
        for f in fns:
            if f["name"] not in need and any(re.search(rf"\b{g}\s*\(", f["body"]) for g in need):
                need.add(f["name"])
                changed = True
    return need


def kernel_msl(name, params, body, consts, helpers, tdecls=""):
    args = [f"device {t} {n} [[buffer({i})]]" if "*" in t else f"constant {t}& {n} [[buffer({i})]]"
            for i, (t, n) in enumerate(params)]
    prologue = ""
    for j, (t, n, dims) in enumerate(consts):
        idx = len(params) + j
        if dims:  # MSL can't put [[buffer]] on an array reference: pass a pointer, view it as the array.
            args.append(f"constant {t}* __c_{n} [[buffer({idx})]]")
            prologue += f"constant {t} (&{n}){dims} = *(constant {t} (*){dims})__c_{n};\n"
        else:
            args.append(f"constant {t}& {n} [[buffer({idx})]]")
    ext = EXTERN_SHARED.findall(body)
    if len(ext) > 1:
        die(f"kernel '{name}': only one extern __shared__ array supported")
    if ext:
        t, n = ext[0]
        args.append(f"threadgroup {' '.join(t.split())}* {n} [[threadgroup(0)]]")
        body = EXTERN_SHARED.sub("", body)
    args += [f"uint3 {b} [[{a}]]" for b, a in zip(BUILTIN_NAMES, BUILTIN_ATTRS)]
    body = "{\n" + tdecls + prologue + device_code(body, builtin_users(helpers))[1:]
    return f"kernel void {name}({', '.join(args)}) {body}\n"


def inline_kernel_headers(src, path, seen=None):
    """Splice in quoted #includes that define kernels, so they get translated.
    #line markers keep compiler messages pointing at the right file and line."""
    seen = seen if seen is not None else {os.path.abspath(path)}

    def splice(m):
        inc = os.path.join(os.path.dirname(os.path.abspath(path)), m.group(1))
        if not os.path.isfile(inc):
            return m.group(0)
        with open(inc) as f:
            text = f.read()
        if "__global__" not in text:
            return m.group(0)
        full = os.path.abspath(inc)
        if full in seen:  # include once
            return ""
        seen.add(full)
        text = inline_kernel_headers(text, full, seen)
        after = src.count("\n", 0, m.start()) + 2
        return f"#line 1 {json.dumps(full)}\n{text}\n#line {after} {json.dumps(os.path.abspath(path))}"

    return INCLUDE.sub(splice, src)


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


def translate(src, path="input.cu"):
    """Return (host C++ source, {kernel name: MSL source})."""
    src = inline_kernel_headers(src, path)
    consts = [(" ".join(t.split()), n, d) for t, n, d in CONSTANT.findall(src)]
    src, helpers = take_device_fns(src)
    for f in helpers:
        if any(uses(f["body"], n) for _, n, _ in consts):
            die(f"__device__ '{f['name']}': __constant__ inside helpers unsupported, use it in the kernel")
    needs = builtin_users(helpers)
    shared_msl = "".join(m + "\n" for m in DEFINE.findall(src))
    shared_msl += "".join(f"constant constexpr {t} {n} = {v};\n" for t, n, v in FILE_CONST.findall(src))
    helpers_msl = shared_msl + "".join(device_fn_msl(f, needs) for f in helpers)

    # Template kernels: one Metal kernel per distinct set of args the host launches with.
    instances = {}  # (name, args text) -> instance name
    for m in LAUNCH.finditer(src):
        if m.group(2) is not None:
            key = (m.group(1), " ".join(m.group(2).split()))
            instances.setdefault(key, f"{key[0]}__{sum(k[0] == key[0] for k in instances)}")

    kernels, msl, host, i = {}, {}, "", 0  # kernels: launch name -> (params, used consts)
    while m := KERNEL.search(src, i):
        name = m.group(2)
        pend = match(src, m.end() - 1, "(", ")")
        if not src[pend:].lstrip().startswith("{"):
            die(f"kernel '{name}': forward declarations unsupported")
        raw_params = split_top(src[m.end():pend - 1])
        bstart = src.index("{", pend)
        bend = match(src, bstart, "{", "}")
        body = src[bstart:bend]
        used = [c for c in consts if uses(body, c[1])]
        if m.group(1) is None:
            variants = [(name, "", {})]
        else:
            tparams = template_params(m.group(1))
            variants = [(inst, *instantiate(tparams, args, name)) for (n, args), inst in instances.items() if n == name]
        decls = []
        for inst, tdecls, types in variants:
            params = []
            for p in raw_params:
                for tn, ta in types.items():
                    p = re.sub(rf"\b{tn}\b", ta, p)
                params.append(parse_param(p))
            kernels[inst] = (params, used)
            msl[inst] = PRELUDE + helpers_msl + kernel_msl(inst, params, body, used, helpers, tdecls)
            # One-line C string (JSON escapes are valid C++ here) so line numbers survive.
            decls.append(f'static silly_kernel {inst} = {{{json.dumps(msl[inst], ensure_ascii=False)}, "{inst}", SILLY_LIB({inst})}};')
        host += src[i:m.start()] + same_lines(src[m.start():bend], " ".join(decls))
        i = bend
    host += src[i:]

    out, i = "", 0
    while m := LAUNCH.search(host, i):
        name = m.group(1)
        if m.group(2) is not None:
            name = instances.get((name, " ".join(m.group(2).split())), name)
        if name not in kernels:
            die(f"launch of unknown kernel '{m.group(1)}'" + (" (template kernels need explicit <args>)"
                                                            if any(k.startswith(name + "__") for k in kernels) else ""))
        cfg_end = host.index(">>>", m.end())
        cfg = split_top(host[m.end():cfg_end])  # grid, block[, shared bytes[, stream]]
        astart = host.index("(", cfg_end)
        aend = match(host, astart, "(", ")")
        args = split_top(host[astart + 1:aend - 1])
        params, used = kernels[name]
        if len(args) != len(params):
            die(f"kernel '{name}' takes {len(params)} args, launched with {len(args)}")
        packed = [f"silly_arg::of<{t}>({a})" for (t, _), a in zip(params, args)]
        packed += [f"silly_arg::sym({n})" for _, n, _ in used]
        smem = f"(size_t)({cfg[2]})" if len(cfg) > 2 else "0"
        stream = f"(cudaStream_t)({cfg[3]})" if len(cfg) > 3 else "0"
        call = f"silly_launch({name}, dim3({cfg[0]}), dim3({cfg[1]}), {smem}, {stream}, {{{', '.join(packed)}}})"
        out += host[i:m.start()] + same_lines(host[m.start():aend], call)
        i = aend
    header = f'#include "cuda_runtime.h"\n#line 1 {json.dumps(os.path.abspath(path))}\n'
    return header + out + host[i:], msl


def build_metallibs(msl, where):
    """Compile each kernel to a .metallib now: device errors become build errors
    (like nvcc) and launches skip the MSL front end. Returns {name: bytes}, or
    None without a Metal toolchain (kernels then compile at first launch)."""
    if not msl:
        return {}
    if subprocess.run(["xcrun", "-f", "metal"], capture_output=True).returncode:
        print(f"sillycc: warning: no Metal compiler, {where} kernels compile at first launch", file=sys.stderr)
        return None
    with tempfile.TemporaryDirectory(prefix="sillycc-") as tmp:
        procs = {}
        for name, src in msl.items():
            base = os.path.join(tmp, name)
            with open(base + ".metal", "w") as f:
                f.write(src)
            procs[name] = subprocess.Popen(["xcrun", "metal", base + ".metal", "-o", base + ".metallib"],
                                           stderr=subprocess.PIPE, text=True)
        libs, failed = {}, False
        for name, p in procs.items():
            _, err = p.communicate()
            if p.returncode:
                failed = True
                print(f"{where}: error: kernel '{name}' failed to compile for Metal:\n{err}", file=sys.stderr)
            else:
                with open(os.path.join(tmp, name + ".metallib"), "rb") as f:
                    libs[name] = f.read()
    if failed:
        sys.exit(1)
    return libs


def embed(host, libs):
    """Put the compiled libraries (or none) in front of the translated host code."""
    first, rest = host.split("\n", 1)
    if not libs:
        return f"{first}\n#define SILLY_LIB(n) nullptr, 0\n{rest}"
    arrays = "".join(f"static const unsigned char __silly_lib_{n}[] = {{{','.join(map(str, b))}}};\n"
                     for n, b in libs.items())
    return f"{first}\n{arrays}#define SILLY_LIB(n) __silly_lib_##n, sizeof(__silly_lib_##n)\n{rest}"


def compile_cu(src, path):
    """Full .cu -> host C++ pipeline used by sillynvcc and CMake."""
    host, msl = translate(src, path)
    return embed(host, build_metallibs(msl, path))


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[2] != "-o":
        die("usage: sillycc.py input.cu -o output.cpp")
    with open(sys.argv[1]) as f:
        host = compile_cu(f.read(), sys.argv[1])
    with open(sys.argv[3], "w") as f:
        f.write(host)
