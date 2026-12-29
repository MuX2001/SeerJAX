"""Run a locally generated 6v6 program once using CUDA C++ or Triton."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch


def run(out, backend):
    if out.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Use a local work directory outside the repository")
    if not torch.cuda.is_available() or not torch.version.cuda:
        raise RuntimeError("An NVIDIA GPU and CUDA-enabled PyTorch are required")
    if backend == "cuda":
        from .cuda import build
    elif backend == "triton":
        from .triton_backend import build
    else:
        raise ValueError("Unknown GPU backend")

    # These are compiler inputs. Only use files produced locally by prepare.py.
    program = json.loads((out / "program.json").read_bytes())
    fields = json.loads((out / "fields.json").read_bytes())
    data = np.load(out / "inputs.npy", allow_pickle=False)
    if data.dtype != np.int64 or data.shape != (program["inputs"], 32):
        raise ValueError("Expected 32 lanes of int64 input planes")
    batch = data.shape[1]
    step = build(program, batch, out)
    x = torch.as_tensor(data, device="cuda")
    y = torch.empty((len(program["outputs"]), batch), dtype=torch.int64, device="cuda")
    result = step(x, y).cpu().numpy()

    def field(name):
        offset, shape, dtype = fields[name]
        planes = result[offset : offset + math.prod(shape)].reshape(*shape, batch)
        if dtype == "bool":
            return planes != 0
        return planes.astype(np.uint32).view(dtype)

    if field(".invalid").any() or not (field(".state.round") == 1).all():
        raise RuntimeError("Expected all battles to complete one legal turn")
    np.save(out / f"{backend}.npy", result, allow_pickle=False)
    print(f"{backend} · {batch} battles · one turn")
    print("Active slots in the first four battles", field(".state.active").T[:4].tolist())
    print("Remaining HP in the first battle", field(".state.hp")[..., 0].tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="Trusted local output directory from prepare")
    parser.add_argument("--backend", required=True, choices=("cuda", "triton"))
    args = parser.parse_args()
    run(args.out.resolve(), args.backend)
