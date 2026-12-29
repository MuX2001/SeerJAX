"""Import pinned OpenSeer data from generated files, without loading its engine.

Run this file with --gen ENGINE_GEN --pools PVP_POOLS_JSON --registry RUNTIME_JSON.
The offline counter exporter writes the registry with --registry.
"""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

REVISION = "9417bbcae01e0ecd09f126341796a0c12c3705bf"
VERSION = "1.3.16"
FROZEN = {
    "roster.json": "89f684d5a00c491e67b801f1060180b9b7ebe875d7fddc26a409c3702c76c4bc",
    "gear.json": "487ba3cd3abe2a4a75d3f5243d465b1378f7b28858d7bcea3a689e73c5f5eeff",
    "ir.json": "7856034d23354de085824b4c6a010470f0e867651c20ce365613c2ad3a712904",
    "pvp_pools.json": "322f3ff64ec22d08cfd8a2cdf6e64a1eb25ea50c51a6c2c335f11cdf168a156f",
    "tables.json": "8a29ffe9db06c91bb39fba2128b43205551dcdb3d990c89285605f13bdc944c8",
}


def _rows(text, field):
    body = text.split(field + "=", 1)[1].split(";", 1)[0]
    return json.loads(body.replace("{", "[").replace("}", "]"))


def _encode(data):
    return (json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def freeze(gen, pools, registry, out):
    inputs = {}

    def read(path):
        raw = path.read_bytes()
        inputs[path.name] = hashlib.sha256(raw).hexdigest()
        return raw

    files = {name: read(gen / name) for name in ("roster.json", "gear.json", "ir.json")}
    files["pvp_pools.json"] = read(pools)
    source = read(gen / "data.inc").decode()
    ir = read(gen / "ir.inc").decode()
    registration = json.loads(read(registry))
    skills = _rows(source, "SKD[NSKILL]")
    skills[0] = [0] * 12
    tables = {
        "types": _rows(source, "TYPES[NTYPE]"),
        "chart": _rows(source, "TMUL[NTYPE][NTYPE]"),
        "pets": _rows(source, "PETD[NPET]"),
        "skills": skills,
        "uses": _rows(source, "EFFU[]"),
        "arguments": _rows(source, "ARGP[]"),
        "ir_rows": _rows(ir, "IRROW[][IRW]"),
        "ir_souls": _rows(ir, "T[][3]"),
        "ir_skills": _rows(ir, "EUIR[]"),
        "ir_codes": {k: int(v) for k, v in re.findall(r"([CAM]_\w+)=(\d+)", ir)},
        "registered": {k: registration[k] for k in ("sm", "eff", "sm_before", "eff_before")},
    }
    files["tables.json"] = _encode(tables)
    outputs = {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()}
    changed = [name for name, digest in outputs.items() if digest != FROZEN[name]]
    if changed:
        raise ValueError(f"Catalog differs from OpenSeer {REVISION[:8]} in {changed}")
    manifest = {
        "revision": REVISION,
        "version": VERSION,
        "sources": inputs,
        "sha256": outputs,
        "counts": {k: len(v) for k, v in tables.items() if isinstance(v, list)},
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, raw in files.items():
        (out / name).write_bytes(raw)
    (out / "manifest.json").write_bytes(_encode(manifest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gen", "pools", "registry"):
        parser.add_argument("--" + name, type=Path, required=True)
    home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    default = Path(os.environ.get("SEER_JAX_DATA") or home / "seerjax")
    parser.add_argument("--out", type=Path, default=default / ("openseer-" + REVISION[:8]))
    freeze(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
