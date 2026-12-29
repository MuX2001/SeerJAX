"""Generate a fixed 6v6 single-step program and CUDA inputs using JAX."""

import argparse
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from seerjax import battle, rules
from seerjax.engine import Build, FixedTeams, Phase, Resistance, Source, compile_scenario
from seerjax.hardware import cuda_device

from . import lower


def scenario():
    """Two fixed six-slot teams, one attack and a ten-point opening shield."""

    def register(book):
        @book.on(Phase.OPEN, Source.SUIT, 1)
        def shield(c, mask):
            c.guard = jnp.where(mask, 10, c.guard)

    move = {
        "id": 1,
        "type": 1,
        "category": 1,
        "power": 80,
        "priority": 0,
        "max_pp": 10,
        "accuracy": 100,
        "must_hit": True,
        "effects": [],
    }
    builds = [
        Build(
            species=i + 1,
            soul=None,
            suit=1,
            trait=None,
            resistance=Resistance(0, 0),
            element=1,
            stats=(400 + i, 200, 180, 150, 150, 120 + i),
            moves=(1,),
        )
        for i in range(12)
    ]
    return compile_scenario(
        engine=rules.OPENSEER,
        pool=FixedTeams(jnp.arange(12, dtype=jnp.int32).reshape(2, 6)),
        moves=[move],
        builds=builds,
        elements=[1],
        relations=jnp.ones((1, 1, 2), jnp.float32),
        registrations=[register],
        item_count=0,
    )


def inputs():
    cuda_device()
    game = scenario()
    seeds = jnp.arange(32, dtype=jnp.uint32)
    states = jax.jit(jax.vmap(lambda seed: battle.reset(seed, rules=game)))(seeds)
    switch = game.switch_start + 1
    choices = jnp.array([[0, 0], [switch, 0], [0, switch], [switch, switch]], jnp.int32)
    return states, jnp.tile(choices, (8, 1))


def pack(tree):
    """Use one int64 plane per scalar field, preserving the original low bits."""
    rows = []
    for value in jax.tree.leaves(jax.device_get(tree)):
        array = np.asarray(value)
        if array.dtype == np.bool_:
            array = array.astype(np.uint32)
        if array.itemsize != 4:
            raise TypeError(f"Unsupported input dtype {array.dtype}")
        rows.append(array.view(np.uint32).reshape(len(array), -1).T)
    return np.ascontiguousarray(np.concatenate(rows), dtype=np.int64)


def prepare(out):
    if out.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Choose an empty output directory outside the repository")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Choose an empty output directory")
    states, actions = inputs()
    lane = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape[1:], x.dtype), (states, actions))
    program = lower.compile_lane(*lane)
    data = pack((states, actions))
    fields = {}
    offset = 0
    for path, field in jax.tree_util.tree_leaves_with_path(jax.eval_shape(lower.lane, *lane)):
        fields[jax.tree_util.keystr(path)] = [offset, field.shape, str(field.dtype)]
        offset += math.prod(field.shape)
    if data.shape[0] != program["inputs"] or offset != len(program["outputs"]):
        raise ValueError("Unexpected field count")
    np.save(out / "inputs.npy", data, allow_pickle=False)
    (out / "program.json").write_text(json.dumps(program))
    (out / "fields.json").write_text(json.dumps(fields, indent=2) + "\n")
    print(f"Prepared {data.shape[1]} fixed 6v6 battles in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    prepare(parser.parse_args().out.resolve())
