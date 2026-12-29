"""Lower one generic lane, including both seats, to a typed scalar program.

Tracing uses the live rule book. NumPy arrays here contain symbolic node IDs,
never battle results. Team indices and joint actions are runtime inputs.
SSA values are allocated to SoA slots after dead-code elimination. A guard
allows CUDA lanes / Triton blocks to bypass a whole branch. A following select
merges the results even when only some lanes in a block took that branch.
"""

import itertools
from collections import ChainMap

import jax
import numpy as np

from seerjax.engine import battle
from seerjax.engine.actions import is_switch

TYPES = {
    "bool": "bool",
    "int32": "i32",
    "uint32": "u32",
    "uint64": "u64",
    "float32": "f32",
    "float64": "f64",
}
DTYPES = {v: np.dtype(k) for k, v in TYPES.items()}
UNARY = {"neg", "abs", "not", "sign", "floor"}
BINARY = {
    "add",
    "sub",
    "mul",
    "div",
    "rem",
    "min",
    "max",
    "and",
    "or",
    "xor",
    "shl",
    "shr",
    "eq",
    "ne",
    "lt",
    "gt",
    "le",
    "ge",
}
ARITY = {
    "input": 0,
    "const": 0,
    "table": 1,
    "cast": 1,
    "select": 3,
    "guard": 1,
    **dict.fromkeys(UNARY, 1),
    **dict.fromkeys(BINARY, 2),
}


def lane(state, actions):
    """The v1 scheduler has exactly two seats so at most two sequential swaps."""

    def combat(s, a):
        s, a, valid, fighting, first = battle._prepare(s, a, battle.legal_mask(s))
        swaps = is_switch(s.scenario, a)
        entered = s
        for take, side in ((swaps.any(), first), (swaps.all(), 1 - first)):
            entered = jax.lax.cond(
                take,
                lambda x, side=side: battle._one_switch(x, a, fighting, side),
                lambda x: x,
                entered,
            )
        return battle._resolve(s, entered, a, valid, fighting)

    if state.draft is None:
        return combat(state, actions)
    return jax.lax.cond(state.drafting, battle._draft_step, combat, state, actions)


def raw(value, dtype):
    arr = np.asarray(value).astype(DTYPES[dtype])
    return int.from_bytes(arr.tobytes(), "little", signed=arr.itemsize == 8)


class Lower:
    def __init__(self):
        self.nodes = []
        self.cache = ChainMap({})
        self.literals = {}
        self.table = []
        self.tables = {}
        self.regions = []
        self.ninput = 0

    def emit(self, op, dtype, *args):
        key = (op, dtype, *args)
        found = self.cache.get(key)
        if found is not None:
            return found
        index = len(self.nodes)
        self.nodes.append(key)
        # Constants can always be hoisted above a guard.
        self.cache.maps[-1 if op == "const" else 0][key] = index
        return index

    def literal(self, x, dtype):
        key = self.emit("const", dtype, raw(x, dtype))
        self.literals[key] = np.asarray(x).astype(DTYPES[dtype]).item()
        return key

    def array(self, value, aval):
        t = TYPES[aval.dtype.name]
        arr = np.asarray(value).astype(aval.dtype, copy=False)
        if arr.size == 1:
            return np.full(aval.shape, self.literal(arr.item(), t), np.int64)
        unique, index = np.unique(arr, return_inverse=True)
        ids = np.array([self.literal(x, t) for x in unique], dtype=np.int64)
        return ids[index].reshape(aval.shape)

    def input(self, aval):
        dtype = TYPES[aval.dtype.name]
        arr = np.empty(aval.shape, dtype=np.int64)
        for ix in np.ndindex(aval.shape):
            arr[ix] = self.emit("input", dtype, self.ninput)
            self.ninput += 1
        return arr

    def op(self, op, dtype, a, b=None, c=None):
        const = self.literals
        if op == "select":
            if b == c:
                return b
            if a in const:
                return b if const[a] else c
            if dtype == "bool" and b in const and c in const:
                return a if const[b] else self.op("not", "bool", a)
            return self.emit(op, dtype, a, b, c)
        if op == "cast":
            if dtype == b:
                return a
            if a in const:
                return self.literal(const[a], dtype)
            return self.emit(op, dtype, a, b)
        if op in UNARY:
            if a in const:
                x = const[a]
                if op == "not":
                    y = not x if dtype == "bool" else ~x
                else:
                    y = {"abs": abs, "neg": np.negative, "sign": np.sign, "floor": np.floor}[op](x)
                return self.literal(y, dtype)
            return self.emit(op, dtype, a)
        if op in ("and", "or", "add", "mul", "eq", "ne", "min", "max", "xor") and a in const:
            a, b = b, a
        if b in const:
            x = const[b]
            if dtype == "bool":
                if op == "and":
                    return a if x else b
                if op == "or":
                    return b if x else a
            if op in ("add", "sub", "shl", "shr", "xor", "or") and x == 0:
                return a
            if op in ("mul", "and") and x == 0:
                return b
            if op in ("mul", "div") and x == 1:
                return a
            if a in const:
                x, y = const[a], const[b]
                if op in ("eq", "ne", "lt", "gt", "le", "ge"):
                    return self.literal(
                        {
                            "eq": x == y,
                            "ne": x != y,
                            "lt": x < y,
                            "gt": x > y,
                            "le": x <= y,
                            "ge": x >= y,
                        }[op],
                        "bool",
                    )
                fn = {
                    "min": min,
                    "max": max,
                    "add": int.__add__,
                    "sub": int.__sub__,
                    "mul": int.__mul__,
                    "and": int.__and__,
                    "or": int.__or__,
                    "xor": int.__xor__,
                }
                if op in fn and dtype in ("i32", "bool"):
                    return self.literal(fn[op](int(x), int(y)), dtype)
        if a == b and op in ("and", "or", "min", "max"):
            return a
        return self.emit(op, dtype, a, b)

    def map(self, op, dtype, args, shape, src=None):
        arrays = [np.broadcast_to(x, shape).flat if x.shape != shape else x.flat for x in args]
        out = np.empty(shape, dtype=np.int64)
        for i, vals in enumerate(zip(*arrays, strict=True)):
            ids = tuple(map(int, vals))
            out.flat[i] = self.op(op, dtype, *ids, *(() if src is None else (src,)))
        return out

    def get(self, data, starts, sizes, dtype):
        # Dynamic reads from immutable book arrays become one indexed load per
        # element. Small dynamic state arrays use selects over the indexed axes.
        fixed = []
        dynamic = []
        for ax, (idx, size, n) in enumerate(zip(starts, sizes, data.shape, strict=True)):
            if idx in self.literals or n == size:
                i = min(n - size, max(0, self.literals.get(idx, 0)))
                fixed.append(slice(i, i + size))
            else:
                idx = self.op(
                    "max",
                    "i32",
                    self.literal(0, "i32"),
                    self.op("min", "i32", idx, self.literal(n - size, "i32")),
                )
                dynamic.append((ax, idx))
                fixed.append(slice(None))
        if not dynamic:
            return data[tuple(fixed)]
        key = (data.shape, data.tobytes())
        if key not in self.tables:
            if all(x in self.literals for x in data.flat):
                self.tables[key] = len(self.table)
                self.table.extend(self.nodes[x][2] for x in data.flat)
            else:
                self.tables[key] = None
        base = self.tables[key]
        if base is not None:
            offset = self.literal(base, "i32")
            for ax, idx in dynamic:
                stride = self.literal(int(np.prod(data.shape[ax + 1 :])), "i32")
                offset = self.op("add", "i32", offset, self.op("mul", "i32", idx, stride))
            static = [s.start or 0 for s in fixed]
            out = np.empty(sizes, dtype=np.int64)
            for ix in np.ndindex(sizes):
                pos = np.ravel_multi_index(tuple(i + j for i, j in zip(static, ix)), data.shape)
                address = self.op("add", "i32", offset, self.literal(pos, "i32"))
                out[ix] = self.emit("table", dtype, address)
            return out
        v = data[tuple(fixed)]
        for ax, idx in dynamic:

            def window(i, v=v, ax=ax):
                return v[(slice(None),) * ax + (slice(i, i + sizes[ax]),)]

            dst = window(0)
            for i in range(1, v.shape[ax] - sizes[ax] + 1):
                test = np.asarray(self.op("eq", "i32", idx, self.literal(i, "i32")))
                dst = self.map("select", dtype, [test, window(i), dst], dst.shape)
            v = dst
        return v

    def gather(self, data, ids, p, shape, dtype):
        dims = p["dimension_numbers"]
        assert not dims.operand_batching_dims
        out = np.empty(shape, dtype=np.int64)
        for ix in np.ndindex(ids.shape[:-1]):
            starts = [self.literal(0, "i32")] * data.ndim
            for a, v in zip(dims.start_index_map, ids[ix], strict=True):
                starts[a] = int(v)
            sub = self.get(data, starts, p["slice_sizes"], dtype)
            j = iter(ix)
            dest = tuple(
                slice(None) if a in dims.offset_dims else next(j) for a in range(len(shape))
            )
            out[dest] = np.squeeze(sub, axis=dims.collapsed_slice_dims)
        return out

    def scatter(self, data, ids, updates, p, dtype, add):
        d = p["dimension_numbers"]
        assert not d.operand_batching_dims
        out = data.copy()
        window = [a for a in range(data.ndim) if a not in d.inserted_window_dims]
        for ix in np.ndindex(updates.shape):
            k = tuple(i for a, i in enumerate(ix) if a not in d.update_window_dims)
            base = [0] * data.ndim
            for a, b in zip(window, d.update_window_dims, strict=True):
                base[a] = ix[b]
            indices = dict(zip(d.scatter_dims_to_operand_dims, map(int, ids[k]), strict=True))
            options = []
            for a, i in enumerate(base):
                v = indices.get(a)
                if v is None or v in self.literals:
                    j = i + self.literals.get(v, 0)
                    options.append([(j, None)] if 0 <= j < data.shape[a] else [])
                else:
                    options.append(
                        [
                            (j, self.op("eq", "i32", v, self.literal(j - i, "i32")))
                            for j in range(data.shape[a])
                        ]
                    )
            for item in itertools.product(*options):
                dest = tuple(j for j, _ in item)
                mask = self.literal(True, "bool")
                for _, cond in item:
                    if cond is not None:
                        mask = self.op("and", "bool", mask, cond)
                value = int(updates[ix])
                old = int(out[dest])
                if add:
                    value = self.op("add", dtype, old, value)
                out[dest] = self.op("select", dtype, mask, value, old)
        return out

    def reduce(self, x, axes, op, dtype):
        free = [a for a in range(x.ndim) if a not in axes]
        rows = x.transpose(*axes, *free).reshape((-1, *(x.shape[a] for a in free)))
        value = np.asarray(rows[0])
        arg = np.full(value.shape, self.literal(0, "i32"))
        for i in range(1, len(rows)):
            nxt = np.asarray(rows[i])
            if op == "argmax":
                test = self.map("gt", dtype, [nxt, value], value.shape)
                arg = self.map(
                    "select", "i32", [test, np.asarray(self.literal(i, "i32")), arg], arg.shape
                )
                value = self.map("max", dtype, [value, nxt], value.shape)
            else:
                value = self.map(op, dtype, [value, nxt], value.shape)
        return arg if op == "argmax" else value

    def cond(self, p, args, avals):
        test = self.op("cast", "bool", int(args[0].item()), "i32")
        arms = []
        for i, branch in enumerate(p["branches"]):
            pred = test if i else self.op("not", "bool", test)
            start = len(self.nodes)
            self.cache = self.cache.new_child()
            arms.append(self.trace(branch, args[1:]))
            self.cache = self.cache.parents
            if start < len(self.nodes):
                self.regions.append((start, len(self.nodes), pred))
        return [
            self.map("select", TYPES[a.dtype.name], [np.asarray(test), y, n], a.shape)
            for a, y, n in zip(avals, arms[1], arms[0], strict=True)
        ]

    def eq(self, e, args):
        op, p = e.primitive.name, e.params
        outs = [v.aval for v in e.outvars]
        shape, dtype = outs[0].shape, TYPES[outs[0].dtype.name]
        src = TYPES[e.invars[0].aval.dtype.name] if e.invars else None
        x = args[0] if args else None
        if op == "optimization_barrier":
            # This constrains XLA rewrites but does not change any lane values.
            return args
        if op == "jit":
            return self.trace(p["jaxpr"], args)
        if op == "cond":
            return self.cond(p, args, outs)
        if op == "scan":
            assert not p["reverse"]
            constants, carry, xs = p["ft_in"].update(args).unpack()
            ys = []
            for i in range(p["length"]):
                row = self.trace(p["jaxpr"], [*constants, *carry, *(np.asarray(v[i]) for v in xs)])
                carry, y = p["ft_out"].update(row).unpack()
                ys.append(y)
            return [*carry, *(np.stack(group) for group in zip(*ys, strict=True))]
        if op == "convert_element_type":
            return [self.map("cast", dtype, args, shape, src)]
        if op == "select_n":
            if src != "bool":
                ret = args[-1]
                for i in reversed(range(len(args) - 2)):
                    mask = self.map("le", src, [x, np.asarray(self.literal(i, src))], shape)
                    ret = self.map("select", dtype, [mask, args[i + 1], ret], shape)
                return [ret]
            assert len(args) == 3
            return [self.map("select", dtype, [x, args[2], args[1]], shape)]
        op = {"shift_right_logical": "shr", "shift_left": "shl"}.get(op, op)
        if op in BINARY or op in UNARY:
            return [self.map(op, src, args, shape)]
        if op == "iota":
            return [self.array(np.indices(shape)[p["dimension"]], outs[0])]
        if op == "broadcast_in_dim":
            old = [1] * len(shape)
            for a, n in zip(p["broadcast_dimensions"], x.shape, strict=True):
                old[a] = n
            return [np.broadcast_to(x.reshape(old), shape)]
        if op == "slice":
            strides = p["strides"] or [1] * x.ndim
            return [x[tuple(map(slice, p["start_indices"], p["limit_indices"], strides))]]
        if op in ("squeeze", "reshape"):
            if p.get("dimensions") is not None and op == "reshape":
                x = x.transpose(p["dimensions"])
            return [x.reshape(shape)]
        if op == "rev":
            return [np.flip(x, axis=p["dimensions"])]
        if op == "transpose":
            return [x.transpose(p["permutation"])]
        if op == "concatenate":
            return [np.concatenate(args, axis=p["dimension"])]
        if op == "stack":
            return [np.stack(args, axis=p["axis"])]
        if op == "unstack":
            return [np.asarray(r) for r in np.moveaxis(x, p["axis"], 0)]
        if op == "gather":
            return [self.gather(*args, p, shape, dtype)]
        if op == "dynamic_slice":
            return [self.get(x, [int(a.item()) for a in args[1:]], shape, dtype)]
        if op in ("scatter", "scatter-add"):
            return [self.scatter(*args, p, dtype, op == "scatter-add")]
        if op == "pad":
            assert all(not c for a, b, c in p["padding_config"])
            return [
                np.pad(
                    x, [(a, b) for a, b, c in p["padding_config"]], constant_values=args[1].item()
                )
            ]
        if op == "cumsum":
            assert not p["reverse"]
            v = np.moveaxis(x, p["axis"], 0).copy()
            for i in range(1, len(v)):
                v[i] = self.map("add", dtype, [np.asarray(v[i - 1]), np.asarray(v[i])], v.shape[1:])
            return [np.moveaxis(v, 0, p["axis"])]
        if op.startswith("reduce_") or op == "argmax":
            kind = op.removeprefix("reduce_")
            return [self.reduce(x, p["axes"], "add" if kind == "sum" else kind, src)]
        raise NotImplementedError(str(e))

    def trace(self, closed, args):
        j = closed.jaxpr
        env = dict(zip(j.invars, args, strict=True))
        for v, c in zip(j.constvars, closed.consts, strict=True):
            env[v] = self.array(c, v.aval)

        def read(v):
            return self.array(v.val, v.aval) if hasattr(v, "val") else env[v]

        for e in j.eqns:
            vs = self.eq(e, [read(x) for x in e.invars])
            for v, val in zip(e.outvars, vs, strict=True):
                assert v.aval.shape == val.shape, (e, val.shape)
                env[v] = val
        return [read(v) for v in j.outvars]

    def program(self, outputs):
        """Prune unused nodes, hoist literals, then recycle dead SSA slots."""
        live = set(outputs) | {p for left, right, p in self.regions}
        for i in reversed(range(len(self.nodes))):
            if i in live:
                n = self.nodes[i]
                live.update(n[2 : 2 + ARITY[n[0]]])
        seq = [(i, self.nodes[i]) for i in sorted(live & self.literals.keys())]
        jumps = {}
        regions = sorted(self.regions, key=lambda r: -r[1])
        positions = {}
        for i in range(len(self.nodes)):
            positions[i] = len(seq)
            for left, right, pred in regions:
                if left == i:
                    jumps[len(seq)] = right
                    seq.append((None, ("guard", "bool", pred)))
            if i in live and i not in self.literals:
                seq.append((i, self.nodes[i]))
        last = {}
        for pc, (i, node) in enumerate(seq):
            for ref in node[2 : 2 + ARITY[node[0]]]:
                last[ref] = pc
        last.update(dict.fromkeys(outputs, len(seq)))
        free, slots, code = [], {}, []
        total = 0
        for pc, (i, node) in enumerate(seq):
            op, ty, *args = node
            n = ARITY[op]
            refs = args[:n]
            args[:n] = [slots[k] for k in refs]
            if op == "guard":
                end = jumps[pc]
                target = positions.get(end, len(seq))
                args.append(target)
                dst = -1
            else:
                if not free:
                    free.append(total)
                    total += 1
                dst = slots[i] = free.pop()
            code.append([op, ty, dst, *args, *([0] * (3 - len(args)))])
            for ref in sorted(set(refs)):
                if last[ref] == pc:
                    free.append(slots.pop(ref))
        return {
            "code": code,
            "table": self.table,
            "registers": total,
            "inputs": self.ninput,
            "outputs": [slots[k] for k in outputs],
        }


def compile_lane(example, actions):
    """Lower a regular OpenSeer rule book, excluding the packed catalog kernel."""
    if example.scenario.full or not example.scenario.book.openseer_extras:
        raise ValueError("Expected an unpacked OpenSeer rule book with sequential switches")
    closed = jax.make_jaxpr(lane)(example, actions)
    compiler = Lower()
    args = [compiler.input(v.aval) for v in closed.jaxpr.invars]
    outputs = compiler.trace(closed, args)
    return compiler.program([int(i) for arr in outputs for i in arr.flat])
