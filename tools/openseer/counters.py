"""Export frozen OpenSeer CntF definitions after handwritten and IR registration."""

import argparse
import hashlib
import json
import struct
import tempfile
from pathlib import Path

import wasmtime as wt

from seerjax.data.paths import JAX_DATA

from . import frontend

_COUNTERS = r"""
extern "C" void init_without_ir() { __wasm_call_ctors(); }
extern "C" int counter_rows(int suit, int id, int count) {
    const CntDef d = suit ? suit_counters(id) : sm_counters(id);
    return count ? d.n : (int)d.f;
}
"""


def _registry(raw, layout):
    """Match sm_done and eff_done by checking the registered handler pointers."""

    def entries(table, kind, handlers):
        record = layout[kind]
        start = layout[table]["addr"]
        result = []
        for index in range(1, layout[table]["count"]):
            base = start + index * record["sizeof"]
            if any(struct.unpack_from("<I", raw, base + record[key])[0] for key in handlers):
                result.append(index)
        return result

    return {
        "sm": entries("SM", "SmDef", ("fn",)),
        "eff": entries("EFF", "EffDef", ("use", "on", "uh", "miss")),
    }


def export(src, gen, out, registry=None):
    with tempfile.TemporaryDirectory(prefix="openseer-counters-") as folder:
        wasm = frontend.build(
            src,
            gen,
            Path(folder) / "tables.wasm",
            extra_source=_COUNTERS,
            extra_exports=("counter_rows", "init_without_ir"),
        )
        store = wt.Store()
        module = wt.Module.from_file(store.engine, str(wasm))
        instance = wt.Instance(store, module, [])
        api = instance.exports(store)
        api["initialize"](store)
        layout = frontend.layout(instance, store)
        raw = api["memory"].read(store)
        if registry:
            # Use a second, independent instance so each runs constructors once.
            cold = wt.Instance(store, module, []).exports(store)
            cold["init_without_ir"](store)
            before = _registry(cold["memory"].read(store), layout)
            flags = _registry(raw, layout)
            flags.update({f"{key}_before": values for key, values in before.items()})
            registry.parent.mkdir(parents=True, exist_ok=True)
            registry.write_text(json.dumps(flags, separators=(",", ":")) + "\n")
    defs = {}
    fmt = struct.Struct("<BBhfI")
    if layout["CntF"]["sizeof"] != fmt.size:
        raise ValueError("Unexpected CntF layout")
    read = api["counter_rows"]
    for suit, (name, stop) in enumerate((("soul", layout["SM"]["count"]), ("suit", 512))):
        group = defs[name] = {}
        for key in range(1, stop):
            n = read(store, suit, key, 1)
            if n:
                addr = read(store, suit, key, 0)
                rows = group[key] = []
                for i in range(n):
                    slot, op, arg, div, ptr = fmt.unpack_from(raw, addr + i * fmt.size)
                    label = raw[ptr : raw.index(0, ptr)].decode()
                    rows.append([slot, op, arg, div, label])
    data = (json.dumps(defs, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    print({k: len(v) for k, v in defs.items()}, hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--gen", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, default=JAX_DATA / "openseer-9417bbca" / "counters.json"
    )
    parser.add_argument("--registry", type=Path, help="Also export IDs for import_catalog.py")
    export(**vars(parser.parse_args()))
