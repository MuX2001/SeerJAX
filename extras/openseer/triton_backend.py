"""One Triton warp per 32 consecutive OpenSeer battles.

A dynamically sized scalar program is too large for a single unrolled Triton
function. Keep its instructions, constant pool and compact live slots on the GPU.
The Python lowering pass specializes the operator set but never sees a battle
result. A guard may skip a whole region only when no lane needs its output.
"""

import hashlib
import importlib.util
import itertools
from collections import Counter
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def _run(X, Slots, Constants, Code, Blocks, B, Number, APPLY: tl.constexpr, WIDTH: tl.constexpr):
    lane = tl.program_id(0) * WIDTH + tl.arange(0, WIDTH)
    live = lane < B
    block = tl.full((), 0, tl.int32)
    while block < Number:
        record = Blocks + block * 4
        begin = tl.load(record)
        end = tl.load(record + 1)
        pred = tl.load(record + 2)
        jump = tl.load(record + 3)
        take = tl.full((), 1, tl.int32)
        if pred >= 0:
            enabled = tl.load(Slots + pred * B + lane, live, 0) != 0
            take = tl.max(enabled.to(tl.int32), 0)
        if take != 0:
            # Lane i is the sole writer and reader of Slots[:, i]. Don't
            # pipeline slot accesses across dependent instructions.
            for pc in tl.range(begin, end, num_stages=1, loop_unroll_factor=1):
                rec = Code + pc * 4
                word = tl.load(rec)
                opcode = word & 255
                dest = word >> 8
                src = tl.load(rec + 1)
                if opcode == 0:
                    value = tl.full((WIDTH,), tl.load(Constants + src), tl.int64)
                elif opcode == 1:
                    value = tl.load(X + src * B + lane, live, 0)
                else:
                    a = tl.load(Slots + src * B + lane, live, 0)
                    if opcode == 2:
                        value = tl.load(Constants + a, live, 0)
                    else:
                        s2 = tl.load(rec + 2)
                        b = tl.load(Slots + s2 * B + lane, live, 0)
                        if opcode == 3:
                            s3 = tl.load(rec + 3)
                            c = tl.load(Slots + s3 * B + lane, live, 0)
                            value = tl.where(a != 0, b, c)
                        else:
                            value = APPLY(opcode, a, b)
                tl.store(Slots + dest * B + lane, value, live)
            block += 1
        else:
            block = jump


@triton.jit
def _gather(Slots, Indices, Y, B, Size, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = i < Size
    slot = tl.load(Indices + i // B, live, 0)
    value = tl.load(Slots + slot * B + i % B, live, 0)
    tl.store(Y + i, value, live)


_TYPES = {
    "bool": "int1",
    "i32": "int32",
    "u32": "uint32",
    "u64": "uint64",
    "f32": "float32",
    "f64": "float64",
}
_BIN = dict(
    add="+",
    sub="-",
    mul="*",
    eq="==",
    ne="!=",
    lt="<",
    gt=">",
    le="<=",
    ge=">=",
    **{"and": "&", "or": "|", "xor": "^"},
)
_SPECIAL = {"const": 0, "input": 1, "table": 2, "select": 3}


def _load(value, ty):
    if ty == "f32":
        return f"{value}.to(tl.int32).to(tl.float32, bitcast=True)"
    if ty == "f64":
        return f"{value}.to(tl.float64, bitcast=True)"
    return f"{value}.to(tl.{_TYPES[ty]})"


def _bits(value, ty):
    if ty == "f32":
        return f"({value}).to(tl.uint32, bitcast=True).to(tl.int64)"
    if ty == "f64":
        return f"({value}).to(tl.int64, bitcast=True)"
    if ty in ("i32", "u32"):
        return f"({value}).to(tl.uint32).to(tl.int64)"
    return f"({value}).to(tl.int64)"


def _expression(op, ty, source):
    """Emit only whitelisted expressions. Both inputs and result use raw bits."""
    a = _load("a", source if op == "cast" else ty)
    b = _load("b", ty)
    if op == "cast":
        result = f"{a}.to(tl.{_TYPES[ty]})" if ty != "bool" else f"{a} != 0"
    elif op in _BIN:
        result = f"{a} {_BIN[op]} {b}"
        if op in ("eq", "ne", "lt", "le", "gt", "ge"):
            ty = "bool"
    elif op in ("max", "min") and ty == "bool":
        symbol = "|" if op == "max" else "&"
        result = f"{a} {symbol} {b}"
    elif op in ("max", "min"):
        result = f"tl.{op}imum({a}, {b})"
    elif op == "div" and ty in ("f32", "f64"):
        result = f"tl.div_rn({a}, {b})" if ty == "f32" else f"{a} / {b}"
    elif op in ("div", "rem"):
        # Signed min/-1 and division by zero have defined raw results in the IR.
        bad = f"(({b} == 0) | ({b} == -1))" if ty == "i32" else f"({b} == 0)"
        divisor = f"tl.where({bad}, 1, {b}).to(tl.{_TYPES[ty]})"
        symbol = "//" if op == "div" else "%"
        special = (
            {"i32": "-1", "u32": "0xffffffff", "u64": "0xffffffffffffffff"}[ty]
            if op == "div"
            else a
        )
        result = f"tl.where({b} == 0, {special}, {a} {symbol} {divisor})"
        if ty == "i32":
            fallback = f"-{a}" if op == "div" else "0"
            result = f"tl.where({b} == -1, {fallback}, {result})"
    elif op in ("shl", "shr"):
        bits = 64 if ty == "u64" else 32
        symbol = "<<" if op == "shl" else ">>"
        fallback = f"{a} >> {bits - 1}" if ty == "i32" and op == "shr" else "0"
        result = (
            f"tl.where({b}.to(tl.uint64) < {bits}, {a} {symbol} ({b} & {bits - 1}), {fallback})"
        )
    elif op == "neg":
        result = f"-{a}"
    elif op == "abs":
        result = f"tl.abs({a})"
    elif op == "sign":
        result = f"(({a} > 0).to(tl.int32) - ({a} < 0).to(tl.int32)).to(tl.{_TYPES[ty]})"
    elif op == "floor":
        result = f"tl.floor({a})"
    elif op == "not":
        result = f"~{a}"
    else:
        raise ValueError(f"Unknown Triton op {op!r}, type {ty!r}")
    return _bits(result, ty)


def _dispatch(kinds, out):
    """Specialize one binary decision tree for the opcodes used by this engine."""

    def emit(keys, pad):
        if not keys:
            return [pad + "r = a"]
        if len(keys) == 1:
            return [pad + "r = " + _expression(*keys[0])]
        n = len(keys) // 2
        return [
            f"{pad}if op < {kinds[keys[n]]}:",
            *emit(keys[:n], pad + "    "),
            f"{pad}else:",
            *emit(keys[n:], pad + "    "),
        ]

    source = "\n".join(
        [
            "import triton",
            "import triton.language as tl",
            "",
            "@triton.jit",
            "def apply(op, a, b):",
            *emit(list(kinds), "    "),
            "    return r",
            "",
        ]
    )
    name = "p0_ops_" + hashlib.sha256(source.encode()).hexdigest()[:24]
    file = out / f"{name}.py"
    file.write_text(source)
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.apply


def _key(op, ty, _, a, b, c):
    return op, ty, b if op == "cast" else None


def _encode(program):
    code = program["code"]
    counts = Counter(_key(*ins) for ins in code if ins[0] not in _SPECIAL and ins[0] != "guard")
    kinds = {key: i + 4 for i, (key, _) in enumerate(counts.most_common())}
    if len(kinds) > 252 or program["registers"] > (1 << 23):
        raise ValueError("Triton instruction field overflow")
    table = list(program["table"])
    boundaries = {0, len(code)}
    packed = []
    for pc, ins in enumerate(code):
        op, _ty, dst, a, b, c = ins
        if op == "guard":
            if not pc < b <= len(code):
                raise ValueError("Only forward guard edges are supported")
            boundaries.update((pc, b))
            packed.append([0, 0, 0, 0])
            continue
        opcode = _SPECIAL[op] if op in _SPECIAL else kinds[_key(*ins)]
        if op == "const":
            table.append(a)
            a = len(table) - 1
        if op == "cast":
            b = a
        packed.append([(dst << 8) + opcode, a, b, c])
    cuts = sorted(boundaries)
    ids = {pc: i for i, pc in enumerate(cuts)}
    blocks = []
    for start, end in itertools.pairwise(cuts):
        if code[start][0] == "guard":
            pred, target = code[start][3:5]
            blocks.append([start + 1, end, pred, ids[target]])
        else:
            blocks.append([start, end, -1, ids[end]])
    return packed, blocks, table, kinds


def build(program, batch, out):
    """Return a CUDA Graph capturable transition with resident code and storage."""
    inputs, outputs = program["inputs"], len(program["outputs"])
    if batch <= 0 or max(program["registers"], inputs, outputs) * batch >= 2**31:
        raise ValueError("Triton plane offset does not fit int32")
    instructions, regions, values, kinds = _encode(program)
    apply = _dispatch(kinds, Path(out))
    code = torch.tensor(instructions, dtype=torch.int32, device="cuda")
    blocks = torch.tensor(regions, dtype=torch.int32, device="cuda")
    table = torch.tensor(values or [0], dtype=torch.int64, device="cuda")
    indices = torch.tensor(program["outputs"], dtype=torch.int32, device="cuda")
    bank = torch.zeros((program["registers"], batch), dtype=torch.int64, device="cuda")
    size = batch * outputs
    meta = {
        "block": 32,
        "warps": 1,
        "regions": len(regions),
        "operators": len(kinds),
        "scratch_bytes": bank.numel() * 8,
        "triton": triton.__version__,
    }

    def launch(x, y):
        for value, n in ((x, inputs), (y, outputs)):
            if (
                value.device != bank.device
                or value.dtype != torch.int64
                or value.shape != (n, batch)
                or not value.is_contiguous()
            ):
                raise ValueError(f"Expected contiguous CUDA int64 [{n}, {batch}]")
        if x.data_ptr() == y.data_ptr():
            raise ValueError("Input and output must be distinct")
        kernel = _run[(triton.cdiv(batch, 32),)](
            x,
            bank,
            table,
            code,
            blocks,
            batch,
            len(regions),
            apply,
            32,
            num_warps=1,
            num_stages=1,
            enable_fp_fusion=False,
        )
        _gather[(triton.cdiv(size, 256),)](bank, indices, y, batch, size, 256)
        if "registers" not in meta:
            meta.update(registers=kernel.n_regs, spills=kernel.n_spills)
            (Path(out) / "triton.ptx").write_text(kernel.asm["ptx"])
        return y

    launch.info = meta
    return launch
