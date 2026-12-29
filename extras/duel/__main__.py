"""Run fixed joint actions through Triton and optionally check the CUDA library."""

import argparse
from pathlib import Path

import torch

from .torch_api import advance, initial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", type=Path, help="Path to the compiled duel shared library")
    args = parser.parse_args()

    # Cross a warp boundary. The last lane passes until the round limit.
    state = initial(33, seed=42)
    pattern = state.new_tensor([[0, 0], [1, 1], [11, 0], [1, 11]])
    actions = pattern[:, None, :].repeat(13, 33, 1)
    actions[:, -1] = 11
    result, events = advance(state, actions, trace=True)
    if events[0, 0, 2].item() != 237 or events[48, -1, 21].item() != 1:
        raise RuntimeError("Unexpected opening damage or round limit")
    print("Triton final state", result[0].tolist())
    if args.cuda:
        actual, trace = advance(state, actions, trace=True, cuda=args.cuda)
        final, _ = advance(state, actions, cuda=args.cuda)
        if not (
            torch.equal(events, trace)
            and torch.equal(actual, result)
            and torch.equal(final, result)
        ):
            raise RuntimeError("CUDA and Triton produced different results")
        print("CUDA and Triton agree on all state and event fields")


if __name__ == "__main__":
    main()
