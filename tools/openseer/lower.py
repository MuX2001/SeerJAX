"""Lower the frozen rules into an indexed, register-based GPU dataflow graph.

This is a build tool. Only the normalized graph and initialized read-only
tables are installed in the dataset. No native or WebAssembly module is
loaded by the battle engine. Structured blocks, stack typing, call signatures and
function pointer tables are all resolved here.
"""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import frontend


def _require(ok, message):
    if not ok:
        raise ValueError(f"Unsupported rule module: {message}")


class Reader:
    def __init__(self, blob):
        self.b = blob
        self.i = 0

    def take(self, n):
        start = self.i
        self.i += n
        if self.i > len(self.b):
            raise ValueError("truncated rules")
        return self.b[start : self.i]

    def byte(self):
        x = self.b[self.i]
        self.i += 1
        return x

    def leb(self, signed=False):
        v = shift = 0
        while True:
            part = self.byte()
            v |= (part & 127) << shift
            shift += 7
            if part < 128:
                return v - (1 << shift) if signed and part & 64 else v

    def blob(self):
        return self.take(self.leb())


def module(data):
    src = Reader(data)
    if src.take(8) != b"\0asm\1\0\0\0":
        raise ValueError("not a wasm32 build")
    sections = {}
    while src.i < len(data):
        kind = src.byte()
        sections[kind] = Reader(src.blob())
    if 2 in sections:
        raise ValueError("host calls not permitted")
    r = sections[1]
    types = []
    for _ in range(r.leb()):
        _require(r.byte() == 96, "expected function type")
        args, results = r.blob(), r.blob()
        _require(len(results) < 2, "multiple return values")
        types.append((len(args), len(results)))
    r = sections[3]
    signatures = [types[r.leb()] for _ in range(r.leb())]
    r = sections[7]
    exports = {}
    for _ in range(r.leb()):
        name, kind, idx = r.blob().decode(), r.byte(), r.leb()
        if kind == 0:
            exports[name] = idx
    r = sections[9]
    indirect = {}
    for _ in range(r.leb()):
        _require(r.leb() == 0 and r.byte() == 0x41, "unexpected indirect function table")
        base = r.leb(True)
        _require(r.byte() == 0x0B, "unterminated table initializer")
        for i in range(r.leb()):
            indirect[base + i] = r.leb()
    r = sections[10]
    funcs = [r.blob() for _ in range(r.leb())]
    _require(len(funcs) == len(signatures), "signature count mismatch")
    return types, signatures, exports, indirect, funcs


OPS = {}


def define(start, typ, names, arity):
    for offset, name in enumerate(names.split()):
        OPS[start + offset] = (typ + name, arity)


for start, ty in [(0x45, "i"), (0x50, "l")]:
    define(start, ty, "zero", 1)
    define(start + 1, ty, "eq ne lt ltu gt gtu le leu ge geu", 2)
for start, ty in [(0x5B, "f"), (0x61, "d")]:
    define(start, ty, "eq ne lt gt le ge", 2)
for start, ty in [(0x67, "i"), (0x79, "l")]:
    define(start, ty, "clz ctz pop", 1)
    define(start + 3, ty, "add sub mul div divu rem remu and or xor shl shr shru rotl rotr", 2)
for start, ty in [(0x8B, "f"), (0x99, "d")]:
    define(start, ty, "abs neg ceil floor trunc round sqrt", 1)
    define(start + 7, ty, "add sub mul div min max copy", 2)
define(
    0xA7,
    "",
    """wrap ftoi ftou dtoi dtou itol utol ftol ftoul dtol dtoul
    itof utof ltof ultof dtof itod utod ltod ultod ftod wrap mov wrap mov
    i8 i16 l8 l16 l32""",
    1,
)
LOADS = [
    "read32",
    "read64",
    "read32",
    "read64",
    "read8s",
    "read8",
    "read16s",
    "read16",
    "read8sl",
    "read8",
    "read16sl",
    "read16",
    "read32sl",
    "read32",
]
STORES = [
    "write32",
    "write64",
    "write32",
    "write64",
    "write8",
    "write16",
    "write8",
    "write16",
    "write32",
]


@dataclass
class Block:
    kind: int
    start: int
    depth: int
    returns: int
    end: int = -1
    other: int = -1


class Graph:
    def __init__(self, data):
        self.types, self.sigs, self.exports, self.indirect, self.funcs = module(data)
        self.ops = {}
        self.nodes = []
        self.branches = []
        self.targets = {}
        self.links = []
        self.frames = []
        self.calls = set()

    def emit(self, name, a=0, b=0, out=0, imm=0, aux=0):
        # Each node names two source slots and one destination within its
        # statically allocated frame. Two more words encode literals/edges.
        _require(0 <= a < 256 and 0 <= b < 256 and 0 <= out < 256, "register index does not fit")
        op = self.ops.setdefault(name, len(self.ops))
        row = [op | (a << 8) | (b << 16) | (out << 24), imm & 0xFFFFFFFF, aux & 0xFFFFFFFF, 0]
        self.nodes.append(row)
        return row

    def lower(self, fid):
        r = Reader(self.funcs[fid])
        args, ret = self.sigs[fid]
        locals_ = args
        for _ in range(r.leb()):
            locals_ += r.leb()
            _require(r.byte() in (0x7F, 0x7E, 0x7D, 0x7C), "unsupported local type")
        self.targets[fid] = len(self.nodes)
        if locals_ != args:
            self.emit("clear", args, locals_)
        sp = high = locals_
        blocks = [Block(0, 0, sp, ret)]
        reloc = []

        def destination(block, pos):
            # Loop branches target the start. Other branches leave the block
            # and place a possible result in the target's first temporary.
            if block.kind == 3 or not block.returns or pos == block.depth + 1:
                return 0
            return ((pos - 1) << 16) | block.depth | (1 << 31)

        while blocks:
            op = r.byte()
            high = max(high, sp)
            if op < 2:
                if op == 0:
                    self.emit("trap")
            elif 2 <= op <= 4:
                t = r.byte()
                _require(t in (0x40, 0x7F, 0x7E, 0x7D, 0x7C), "unsupported block type")
                if op == 4:
                    sp -= 1
                    jump = self.emit("unless", sp)
                block = Block(op, len(self.nodes), sp, int(t != 0x40))
                if op == 4:
                    reloc.append((jump, 1, block, True))
                blocks.append(block)
            elif op == 5:
                block = blocks[-1]
                reloc.append((self.emit("jump"), 1, block, False))
                block.other = len(self.nodes)
                sp = block.depth
            elif op == 11:
                block = blocks.pop()
                block.end = len(self.nodes)
                sp = block.depth + block.returns
                if not blocks:
                    self.emit("return", locals_, ret)
            elif op in (12, 13):
                block = blocks[-1 - r.leb()]
                sp -= int(op == 13)
                edge = self.emit(
                    "when" if op == 13 else "jump",
                    sp if op == 13 else 0,
                    aux=destination(block, sp),
                )
                reloc.append((edge, 1, block, False))
            elif op == 14:
                sp -= 1
                n = r.leb()
                self.emit("switch", sp, imm=len(self.branches), aux=n)
                for _ in range(n + 1):
                    block = blocks[-1 - r.leb()]
                    edge = [0, destination(block, sp)]
                    self.branches.append(edge)
                    reloc.append((edge, 0, block, False))
            elif op == 15:
                self.emit("return", sp - ret, ret)
            elif op in (16, 17):
                index = r.leb()
                count, returns = self.sigs[index] if op == 16 else self.types[index]
                if op == 17:
                    _require(r.leb() == 0, "nonzero table or memory ID")
                    sp -= 1
                    self.emit("invoke", sp, out=sp - count)
                else:
                    self.calls.add(index)
                    self.links.append((self.emit("call", out=sp - count), index))
                sp += returns - count
            elif op == 26:
                sp -= 1
            elif op == 27:
                sp -= 3
                self.emit("select", sp, sp + 1, sp, sp + 2)
                sp += 1
            elif 32 <= op <= 34:
                local = r.leb()
                if op == 32:
                    self.emit("mov", local, out=sp)
                    sp += 1
                else:
                    self.emit("mov", sp - 1, out=local)
                    sp -= int(op == 33)
            elif op in (35, 36):
                if r.leb() != 0:
                    raise ValueError("non-stack mutable global")
                if op == 35:
                    self.emit("getsp", out=sp)
                    sp += 1
                else:
                    sp -= 1
                    self.emit("setsp", sp)
            elif 40 <= op <= 62:
                align, offset = r.leb(), r.leb()
                if op < 54:
                    self.emit(LOADS[op - 40], sp - 1, out=sp - 1, imm=offset, aux=align)
                else:
                    sp -= 2
                    self.emit(STORES[op - 54], sp, sp + 1, imm=offset, aux=align)
            elif 65 <= op <= 68:
                value = (
                    r.leb(True)
                    if op <= 66
                    else int.from_bytes(r.take(4 if op == 67 else 8), "little")
                )
                self.emit("literal", out=sp, imm=value, aux=value >> 32 if op in (66, 68) else 0)
                sp += 1
            elif op in OPS:
                name, n = OPS[op]
                sp -= n
                self.emit(name, sp, sp + 1 if n == 2 else 0, sp)
                sp += 1
            elif op == 252:
                sub = r.leb()
                if sub not in (10, 11):
                    raise ValueError(("extension", sub))
                _require(r.leb() == 0, "nonzero table or memory ID")
                if sub == 10:
                    _require(r.leb() == 0, "nonzero table or memory ID")
                sp -= 3
                self.emit("copy" if sub == 10 else "fill", sp, sp + 1, imm=sp + 2)
            else:
                raise ValueError(("operation", op, fid))
        for row, word, block, other in reloc:
            row[word] = (
                block.start
                if block.kind == 3
                else block.other
                if other and block.other >= 0
                else block.end
            )
        self.frames.append(high)
        _require(r.i == len(r.b), "trailing code in function body")

    def build(self):
        self.emit("trap")
        self.emit("finish")
        entries = ("begin", "advance", "refresh", "sm_counts", "suit_counts")
        self.calls = set(self.indirect.values()) | {self.exports[x] for x in entries}
        while missing := self.calls - self.targets.keys():
            for fid in sorted(missing):
                self.lower(fid)
        for row, index in self.links:
            row[1] = self.targets[index]
        indirect = [0] * (max(self.indirect) + 1)
        for slot, index in self.indirect.items():
            indirect[slot] = self.targets[index]
        return {
            "entry": {k: self.targets[self.exports[k]] for k in entries},
            "operations": list(self.ops),
            "frames": len(self.frames),
            "max_frame": max(self.frames),
            "counts": dict(Counter(list(self.ops)[x[0] & 255] for x in self.nodes)),
        }, {
            "nodes": np.asarray(self.nodes, "<u4"),
            "branches": np.asarray(self.branches, "<u4").reshape(-1, 2),
            "targets": np.asarray(indirect, "<u4"),
        }


def snapshot(data):
    """Construct only static lookup tables and hook dispatch. No match is run."""
    import wasmtime as wt

    store = wt.Store()
    mod = wt.Module(store.engine, data)
    instance = wt.Instance(store, mod, [])
    api = instance.exports(store)
    api["initialize"](store)
    memory = api["memory"].read(store)
    meta = {
        "layout": frontend.layout(instance, store),
        "stack": api["__stack_pointer"].value(store),
        **{
            k: api[k](store)
            for k in ("addr_env", "addr_b", "addr_specs", "addr_mask", "size_env", "size_b")
        },
    }
    return meta, np.frombuffer(memory, dtype="<u4")


def config_literal(meta, nodes):
    """Locate the packed Cfg defaults in the begin prologue for static specialization."""
    layout = meta["layout"]
    fields = layout["Cfg"]
    names = ("allow_pass", "det", "full_info", "crit_res_def", "st_min", "st_max")
    if tuple(fields[k] for k in names) != (2, 3, 4, 5, 6, 8):
        raise ValueError("Unexpected configuration layout")
    address = meta["addr_b"] + layout["B"]["cfg"] + fields["allow_pass"]
    ops = meta["operations"]
    for i in range(meta["entry"]["begin"], meta["entry"]["advance"]):
        op, target, *_ = map(int, nodes[i])
        if ops[op & 255] == "call":
            break
        if ops[op & 255] == "write64" and target == address:
            literal, low, high, _ = map(int, nodes[i - 1])
            if (
                ops[literal & 255] == "literal"
                and literal >> 24 == (op >> 16) & 255
                and (low, high) == (1 << 24, 2 | (3 << 16))
            ):
                return i - 1
    raise ValueError("The compiled rule entry does not expose the expected Cfg defaults")


def freeze(path, out):
    from seerjax.rules import OPENSEER_REVISION

    data = Path(path).read_bytes()
    meta, tables = Graph(data).build()
    info, tables["constants"] = snapshot(data)
    meta.update(info, revision=OPENSEER_REVISION, format=2)
    meta["config_literal"] = config_literal(meta, tables["nodes"])
    meta["source_sha256"] = hashlib.sha256(data).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    for key, table in tables.items():
        raw = table.tobytes()
        (out / f"{key}.u32").write_bytes(raw)
        meta[key] = {"shape": table.shape, "sha256": hashlib.sha256(raw).hexdigest()}
    (out / "graph.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta["entry"], meta["frames"], meta["counts"], meta["max_frame"])


if __name__ == "__main__":
    import argparse

    from seerjax.full.catalog import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("module", type=Path)
    p.add_argument("--out", type=Path, default=ROOT)
    a = p.parse_args()
    freeze(a.module, a.out)
