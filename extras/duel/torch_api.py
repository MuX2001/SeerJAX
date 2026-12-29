"""Run a fixed duel on CUDA tensors using Triton or the compiled CUDA library."""

import ctypes
from functools import cache
from pathlib import Path

import torch

from . import OPENING


@cache
def _launch(path):
    launch = ctypes.CDLL(str(path)).launch_duel
    launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    launch.restype = ctypes.c_int
    return launch


def initial(batch, *, seed=0, device="cuda"):
    """Give each lane its own initial RNG word. The high word starts at zero."""
    if type(batch) is not int or not 1 <= batch <= (2**31 - 1) // 36:
        raise ValueError("Expected a positive batch within the kernel indexing limit")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Expected a uint32 seed")
    if torch.device(device).type != "cuda" or not torch.version.cuda:
        raise ValueError("An NVIDIA CUDA device is required")
    state = torch.tensor(OPENING, dtype=torch.int32, device=device).repeat(batch, 1)
    state[:, 17] = torch.arange(batch, device=device) + seed
    return state


def advance(state, actions, *, trace=False, cuda=None):
    """Enqueue one scan on the current stream. Return (new state, optional events)."""
    if not torch.version.cuda or not all(
        x.is_cuda and x.dtype == torch.int32 and x.is_contiguous() for x in (state, actions)
    ):
        raise ValueError("Expected contiguous CUDA int32 tensors")
    if state.device != actions.device or state.ndim != 2 or state.shape[1] != len(OPENING):
        raise ValueError("Expected state [B, 23] on the action device")
    batch = state.shape[0]
    if actions.ndim != 3 or actions.shape[1:] != (batch, 2):
        raise ValueError("Expected actions [T, B, 2]")
    turns = actions.shape[0]
    if not 0 < batch * turns * 36 < 2**31:
        raise ValueError("Expected nonempty inputs within the kernel indexing limit")
    with torch.cuda.device(state.device):
        output = torch.empty_like(state)
        events = state.new_empty((turns, batch, 36)) if trace else None
        if cuda is None:
            from .triton_duel import _duel

            _duel[((batch + 31) // 32,)](
                state, actions, output, events, batch, turns, trace, 32, num_warps=1
            )
        else:
            if actions.data_ptr() % 8:
                raise ValueError("CUDA int2 action pairs require 8-byte alignment")
            status = _launch(Path(cuda).resolve(strict=True))(
                state.data_ptr(),
                actions.data_ptr(),
                output.data_ptr(),
                events.data_ptr() if trace else None,
                batch,
                turns,
                torch.cuda.current_stream().cuda_stream,
            )
            if status:
                raise RuntimeError(f"CUDA duel launch failed with status {status}")
    return output, events
