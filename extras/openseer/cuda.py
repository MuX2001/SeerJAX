"""Generate one CUDA thread per independent OpenSeer rule transition.

Each straight-line region uses C++ scalar temporaries. Only values crossing
function boundaries live in the per-lane global workspace. A guard encloses
actual device calls, so a non-switching lane can skip all switch hooks.
"""

import ctypes as ct
import hashlib
import os
import re
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_BINARY = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "and": "&",
    "or": "|",
    "xor": "^",
    "eq": "==",
    "ne": "!=",
    "lt": "<",
    "gt": ">",
    "le": "<=",
    "ge": ">=",
}
_CALLS = {
    "div": "quotient",
    "rem": "remainder_int",
    "min": "min",
    "max": "max",
    "shl": "shift_left",
    "shr": "shift_right",
}
_UNARY = {"cast", "neg", "abs", "not", "sign", "floor", "table"}
_TYPES = {"bool", "i32", "u32", "u64", "f32", "f64"}


def _sources(ins):
    op, _, _, a, b, c = ins
    if op in ("const", "input"):
        return ()
    if op in _UNARY:
        return (a,)
    if op in _BINARY or op in _CALLS:
        return a, b
    if op == "select":
        return a, b, c
    raise ValueError(f"Unexpected op {ins}")


def _expression(ins, get):
    op, dtype, _, a, b, c = ins
    if dtype not in _TYPES:
        raise ValueError(ins)
    decode = {"f32": "as_f32", "f64": "as_f64"}
    if op == "input":
        return f"x[{a} * n]"
    if op == "const":
        return f"0x{a & ((1 << 64) - 1):x}ULL"
    if op == "table":
        return f"table[u32({get(a)})]"
    if op == "select":
        return f"{get(a)} ? {get(b)} : {get(c)}"
    if op == "cast":
        if b not in _TYPES:
            raise ValueError(ins)
        return f"bits({dtype}({decode.get(b, b)}({get(a)})))"

    def read(slot):
        return f"{decode.get(dtype, dtype)}({get(slot)})"

    x = read(a)
    if op in _BINARY:
        y = read(b)
        if op in ("eq", "ne", "lt", "gt", "le", "ge"):
            return f"bits({x} {_BINARY[op]} {y})"
        if dtype == "i32" and op in ("add", "sub", "mul"):
            # Use wraparound arithmetic in C++, including for negative operands.
            x, y = f"u32({x})", f"u32({y})"
        expr = f"{x} {_BINARY[op]} {y}"
    elif op in _CALLS:
        expr = f"{_CALLS[op]}({x}, {read(b)})"
    elif op == "neg":
        expr = f"0u - u32({x})" if dtype == "i32" else f"-{x}"
    elif op == "abs":
        if dtype in {"u32", "u64"}:
            return get(a)
        expr = f"{x} < 0 ? 0u - u32({x}) : u32({x})" if dtype == "i32" else f"abs({x})"
    elif op == "not":
        expr = ("!" if dtype == "bool" else "~") + x
    elif op == "sign":
        expr = f"{x} != 0" if dtype in {"u32", "u64"} else f"({x} > 0) - ({x} < 0)"
    elif op == "floor":
        expr = f"floor({x})"
    else:
        raise ValueError(ins)
    return f"bits({dtype}({expr}))"


def _regions(code, chunk):
    """Cut at both ends of guards. No lane ever syncs with another lane."""
    pc, ends = 0, []
    while pc < len(code):
        op, _, _, pred, end, _ = code[pc]
        limit = ends[-1] if ends else len(code)
        if op == "guard":
            if not pc < end <= limit:
                raise ValueError(f"Bad or crossing guard at {pc} -> {end}")
            ends.append(end)
            yield "if", pred, end
            pc += 1
        else:
            start = pc
            while pc < min(start + chunk, limit) and code[pc][0] != "guard":
                pc += 1
            yield "region", start, pc
        while ends and pc == ends[-1]:
            yield "end", None, ends.pop()


def _source(program, chunk=1024):
    code = program["code"]
    regions = list(_regions(code, chunk))
    # Include bypass edges in liveness: a register written only on the taken
    # edge may still be needed with its old value on the other edge.
    live = set(program["outputs"])
    bypass = []
    spills = {}
    for kind, start, end in reversed(regions):
        if kind == "end":
            bypass.append(live.copy())
        elif kind == "if":
            live |= bypass.pop()
            live.add(start)
        else:
            writes = {ins[2] for ins in code[start:end]}
            spills[start] = sorted(live & writes)
            for ins in reversed(code[start:end]):
                live.discard(ins[2])
                live.update(_sources(ins))

    header = Path(__file__).with_name("ops.cuh").read_text().replace("#pragma once\n", "")
    source = [header]
    calls = [
        'extern "C" __global__ void transition(const u64* __restrict__ x,',
        "    const u64* __restrict__ table, u64* __restrict__ r,",
        "    u64* __restrict__ y, unsigned n) {",
        "  const unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;",
        "  if (lane >= n) return;",
        "  x += lane; r += lane; y += lane;",
    ]
    # The lowerer hoists all literal words before the executable instructions.
    # Rematerialize them in later functions while their original register is
    # still live. A write in *any* branch permanently invalidates this fact.
    known = {}
    for ins in code:
        if ins[0] != "const":
            break
        known[ins[2]] = _expression(ins, None)
    for kind, start, end in regions:
        if kind == "if":
            calls.append(f"  if (r[{start} * n]) {{")
            continue
        if kind == "end":
            calls.append("  }")
            continue
        calls.append(f"  region_{start}(x, table, r, n);")
        source.append(
            f"__device__ __noinline__ void region_{start}(const u64* __restrict__ x, "
            "const u64* __restrict__ table, u64* __restrict__ r, unsigned n) {"
        )
        local = {}

        def get(slot, local=local):
            return local.get(slot, known.get(slot, f"r[{slot} * n]"))

        for pc in range(start, end):
            ins = code[pc]
            source.append(f"  const u64 v{pc} = {_expression(ins, get)};")
            local[ins[2]] = f"v{pc}"
            if ins[0] != "const":
                known.pop(ins[2], None)
        for slot in spills[start]:
            source.append(f"  r[{slot} * n] = {local[slot]};")
        source.append("}")
    for i, slot in enumerate(program["outputs"]):
        calls.append(f"  y[{i} * n] = r[{slot} * n];")
    calls.append("}")
    calls.append("""
extern "C" int enqueue(const u64* x, const u64* table, u64* r, u64* y,
                       unsigned n, unsigned block, cudaStream_t stream) {
    transition<<<(n + block - 1) / block, block, 0, stream>>>(x,table,r,y,n);
    return int(cudaGetLastError());
}
""")
    return "\n".join(source + calls), len(spills), sum(map(len, spills.values()))


def _units(src):
    """Separate device functions before invoking NVCC to bound front-end cost."""
    body, sep, main = src.partition('extern "C" __global__')
    head, *parts = re.split(r"(?=__device__ __noinline__ void region_)", body)
    declarations = "".join(part.split("{", 1)[0] + ";\n" for part in parts)
    yield head + declarations + sep + main
    for i in range(0, len(parts), 10):
        yield head + "".join(parts[i : i + 10])


def _compile(src, out, arch):
    root = Path(os.environ["UV_PROJECT_ENVIRONMENT"]).resolve()
    (nvcc,) = root.glob("lib/python*/site-packages/nvidia/cu13/bin/nvcc")
    lib = nvcc.parents[1] / "lib"
    units = list(_units(src))
    objects = [f"part{i}.o" for i in range(len(units))]
    common = [
        str(nvcc),
        "-std=c++17",
        "-O3",
        f"-arch=sm_{arch}",
        "--fmad=false",
        "--split-compile=4",
        "-Xcompiler=-fPIC",
    ]
    jobs = [
        [*common, "-Xptxas=-v", "-dc", f"part{i}.cu", "-o", obj] for i, obj in enumerate(objects)
    ]
    commands = [
        [str(nvcc), "--version"],
        [*common, "-dlink", *objects, "-o", "step.o"],
        [
            "g++",
            "-shared",
            "-o",
            "step.so",
            "step.o",
            *objects,
            f"-L{lib}",
            f"-Wl,-rpath,{lib}",
            "-l:libcudart.so.13",
        ],
    ]
    # The content key makes a second build for a different B share the binary,
    # while a changed rule graph, GPU target or toolchain gets a fresh directory.
    key = hashlib.sha256(src.encode())
    key.update(str((commands, jobs, nvcc.stat().st_mtime_ns)).encode())
    path = Path(out).resolve() / ("cuda-" + key.hexdigest()[:16])
    path.mkdir(exist_ok=True)
    library = path / "step.so"
    if not library.exists():
        (path / "step.cu").write_text(src)
        env = dict(os.environ)
        env.setdefault("TMPDIR", str(path))
        with (path / "compile.log").open("w") as log:
            for cmd in commands:
                if "-dlink" in cmd:
                    for i, unit in enumerate(units):
                        (path / f"part{i}.cu").write_text(unit)
                        print(shlex.join(jobs[i]), file=log, flush=True)

                    def compile_one(job):
                        subprocess.run(
                            job, cwd=path, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
                        )

                    with ThreadPoolExecutor(max_workers=4) as pool:
                        list(pool.map(compile_one, jobs))
                print(shlex.join(cmd), file=log, flush=True)
                subprocess.run(
                    cmd, cwd=path, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
                )
    return library


def build(program, batch, out):
    """Compile, allocate and return a stream-ordered, CUDA-graph-safe step."""
    import torch

    device = torch.device("cuda", torch.cuda.current_device())
    major, minor = torch.cuda.get_device_capability(device)
    arch = f"{major}{minor}"
    src, regions, saves = _source(program)
    library = _compile(src, out, arch)
    launch = ct.CDLL(str(library)).enqueue
    launch.argtypes = [ct.c_void_p] * 4 + [ct.c_uint, ct.c_uint, ct.c_void_p]
    launch.restype = ct.c_int
    regs = program["registers"]
    n_in = program["inputs"]
    n_out = len(program["outputs"])
    if batch <= 0 or max(regs, n_in, n_out) * batch >= 2**32:
        raise ValueError("CUDA plane offset does not fit u32")
    workspace = torch.zeros((regs, batch), dtype=torch.int64, device=device)
    table = torch.as_tensor(program["table"], dtype=torch.int64, device=device)
    block = 64

    def step(x, y):
        for data, planes in ((x, n_in), (y, n_out)):
            if (
                data.shape != (planes, batch)
                or data.dtype != torch.int64
                or data.device != device
                or not data.is_contiguous()
            ):
                raise ValueError(f"Expected contiguous CUDA int64 [{planes},{batch}]")
        if x.data_ptr() == y.data_ptr():
            raise ValueError("Input and output must be distinct")
        stream = torch.cuda.current_stream(device)
        error = launch(
            x.data_ptr(),
            table.data_ptr(),
            workspace.data_ptr(),
            y.data_ptr(),
            batch,
            block,
            stream.cuda_stream,
        )
        if error:
            raise RuntimeError(f"OpenSeer CUDA step launch failed with error {error}")
        return y

    step.info = {
        "arch": arch,
        "block": block,
        "literal_propagation": True,
        "source_sha256": hashlib.sha256(src.encode()).hexdigest(),
        "library": str(library),
        "regions": regions,
        "scratch_writes": saves,
        "workspace_bytes": workspace.numel() * workspace.element_size(),
    }
    return step
