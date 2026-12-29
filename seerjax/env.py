"""Batched, independent battles with automatic per-lane restart on CUDA."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from . import battle, entities
from .engine import Scenario
from .engine.battle import step_observed
from .hardware import cuda_device

RESET_INCREMENT = 0x9E3779B9


class Arena(NamedTuple):
    """One shared scenario and a leading batch axis on all dynamic arrays."""

    state: battle.State
    seeds: Array
    history: entities.History | None


def reset(scenario: Scenario, seed: int | Array, batch: int, *, history: bool = False) -> Arena:
    """Start a batch with consecutive uint32 seeds. Keep batch and history static in jit."""
    cuda_device()
    if type(batch) is not int or batch < 1:
        raise ValueError("expected a positive integer batch size")
    if type(history) is not bool:
        raise ValueError("expected a boolean history flag")
    if type(seed) is int:
        if not 0 <= seed < 2**32:
            raise ValueError("seed outside uint32")
    elif getattr(seed, "shape", None) != () or seed.dtype != jnp.uint32:
        raise ValueError("expected a scalar uint32 seed")
    seeds = jnp.arange(batch, dtype=jnp.uint32) + jnp.uint32(seed)
    state = jax.vmap(lambda s: battle.reset(s, scenario.size, rules=scenario))(seeds)
    return Arena(state, seeds, entities.empty_history(batch) if history else None)


def observe(arena: Arena) -> battle.View | entities.Entities:
    """Return the two seat views per lane. History enables structured observations."""
    if arena.history is None:
        return jax.vmap(battle.observe)(arena.state)
    return jax.vmap(entities.observe)(arena.state, arena.history)


def _restart_finished(state, seeds):
    """Pack finished lane IDs and restart only occupied blocks on the GPU."""
    batch = seeds.shape[0]
    width = min(256, (batch + 3) // 4)
    capacity = ((batch + width - 1) // width) * width
    # Scatter only finished lanes. Distinct out-of-range IDs pad the last
    # block so writeback never changes a live game.
    ranks = jnp.cumsum(state.done, dtype=jnp.int32)
    positions = jnp.where(state.done, ranks - 1, capacity)
    lanes = batch + jnp.arange(capacity, dtype=jnp.int32)
    lanes = lanes.at[positions].set(jnp.arange(batch, dtype=jnp.int32), mode="drop")

    def restart_block(i, current):
        ids = jax.lax.dynamic_slice_in_dim(lanes, i * width, width)
        keys = seeds.at[ids].get(mode="fill", fill_value=0)
        fresh = jax.vmap(battle.restart, in_axes=(None, 0))(state, keys)

        def update(old, new):
            return old.at[ids].set(new, indices_are_sorted=True, unique_indices=True, mode="drop")

        return jax.tree.map(update, current, fresh)

    blocks = (ranks[-1] + width - 1) // width
    # Skip the loop condition on the common zero- and one-block paths.
    return jax.lax.switch(
        jnp.minimum(blocks, 2),
        (
            lambda s: s,
            lambda s: restart_block(0, s),
            lambda s: jax.lax.fori_loop(0, blocks, restart_block, s),
        ),
        state,
    )


def step(arena: Arena, actions: Array) -> tuple[Arena, battle.Transition]:
    """Apply integer actions [batch, 2] and return (next arena, original transition).

    The transition contains the terminal rewards and done flags before automatic
    restart. Only finished lanes advance their seed and clear their history.
    """
    if actions.shape != (arena.seeds.size, 2) or not jnp.issubdtype(actions.dtype, jnp.integer):
        raise ValueError("expected integer actions of shape [batch, 2]")
    if arena.state.scenario.engine.openseer:
        masks = jax.vmap(battle.legal_mask)(arena.state)
        tr = step_observed(arena.state, actions, masks)
    else:
        tr = jax.vmap(battle.step)(arena.state, actions)
    seeds = arena.seeds + tr.state.done.astype(jnp.uint32) * jnp.uint32(RESET_INCREMENT)
    state = _restart_finished(tr.state, seeds)
    history = arena.history
    if history is not None:
        history = jax.vmap(entities.record)(history, arena.state, tr.state)
    return Arena(state, seeds, history), tr
