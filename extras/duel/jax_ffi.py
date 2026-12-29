"""Build the restricted duel kernel and invoke it on XLA's CUDA stream."""

import ctypes
import subprocess
import sysconfig
import tempfile
from functools import cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from seerjax.hardware import cuda_device

from . import OPENING


@cache
def bind():
    """Build once in a temporary directory and retain the loaded library."""
    cuda_device()
    source = Path(__file__).resolve().parent
    cuda = Path(sysconfig.get_paths()["purelib"]) / "nvidia/cu13"
    with tempfile.TemporaryDirectory(prefix="seerjax-duel-") as work:
        obj = Path(work) / "duel.o"
        library = Path(work) / "duel.so"
        subprocess.run(
            [
                cuda / "bin/nvcc",
                "-O3",
                "-std=c++17",
                "-arch=native",
                "-Xcompiler=-fPIC",
                "-c",
                source / "duel_ffi.cu",
                "-o",
                obj,
            ],
            check=True,
            cwd=work,
        )
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-fPIC",
                "-shared",
                f"-I{jax.ffi.include_dir()}",
                f"-I{cuda}/include",
                source / "duel_ffi.cpp",
                obj,
                f"-L{cuda}/lib",
                f"-Wl,-rpath,{cuda}/lib",
                "-l:libcudart.so.13",
                "-o",
                library,
            ],
            check=True,
            cwd=work,
        )
        code = ctypes.CDLL(str(library))
    jax.ffi.register_ffi_target("seerjax_duel", jax.ffi.pycapsule(code.SeerDuel), platform="CUDA")
    return code


def advance(state, actions):
    """Advance valid int32 state [B, 23] using action IDs 0, 1 or 11 in [T, B, 2]."""
    if state.ndim != 2 or state.shape[1] != 23 or state.dtype != jnp.int32:
        raise ValueError("Expected int32 state [B, 23]")
    if actions.ndim != 3 or actions.shape[1:] != (state.shape[0], 2) or actions.dtype != jnp.int32:
        raise ValueError("Expected int32 actions [T, B, 2]")
    bind()
    fn = jax.ffi.ffi_call("seerjax_duel", jax.ShapeDtypeStruct(state.shape, state.dtype))
    return fn(state, actions, block=np.int32(64), tile=np.int32(1))


if __name__ == "__main__":
    cuda_device()
    state = jnp.tile(jnp.array(OPENING, jnp.int32), (33, 1))
    actions = jnp.zeros((1, 33, 2), jnp.int32)
    result = jax.jit(advance)(state, actions)
    if not (result[:, 2] == 237).all():
        raise RuntimeError("Unexpected opening turn")
    print("CUDA duel via JAX FFI", result.shape, result[0, :3])
