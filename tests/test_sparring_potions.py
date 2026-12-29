"""Potion interactions of the additional OpenSeer sparring moves."""

import jax
import jax.numpy as jnp
import pytest

from seerjax import battle, rules
from seerjax.engine import Build, FixedTeams, Resistance, compile_scenario, potions
from seerjax.engine import battle as engine
from seerjax.engine.context import Context
from seerjax.mechanics import registrations, sparring_skills, sparring_souls


@pytest.fixture(scope="module")
def initial():
    effects = [(1897, (2, 200, 2, 50)), (2469, ()), (2093, (4, 3, 2, 2, 100))]
    scenario = compile_scenario(
        engine=rules.OPENSEER,
        pool=FixedTeams(jnp.array([[0, 0], [0, 0]], jnp.int32)),
        builds=[
            Build(1, None, 0, None, Resistance(0, 0), 1, (1000, 100, 100, 100, 100, 100), (1, 2, 3))
        ],
        moves=[
            {
                "id": i,
                "type": 1,
                "category": 4,
                "power": 0,
                "priority": 0,
                "max_pp": 5,
                "accuracy": 100,
                "must_hit": True,
                "effects": [e],
            }
            for i, e in enumerate(effects, 1)
        ],
        elements=[1, 80],
        relations=jnp.ones((2, 2, 2)),
        registrations=(*registrations(), sparring_souls.register, sparring_skills.register),
        pots=1,
    )
    s = jax.jit(engine.start)(jnp.uint32(9), scenario)
    return s._replace(hp=s.hp.at[:, 0].set(250))


@jax.jit
def trigger(s, move, first):
    s = s._replace(stats=s.stats.at[0, 0, 5].set(jnp.where(first, 200, 50)))
    s, plan = engine._plan(s, jnp.array([move - 1, 0]))
    c = Context(s)
    for name in ("ghost_attack", "ghost_guard", "ghost_pink", "ghost_pierce"):
        c.set(name, jnp.array([move == 2, False]), 1)
    c.barrier = jnp.where(move == 3, 1000, 0) + c.zero
    # Read the clocks immediately after use, before the end-of-turn decrement.
    (result, _), _ = engine._action(plan, (c.finish(), s.last), 0)
    return result


@jax.jit
def drink(s):
    c = Context(s)
    potions.apply(c, jnp.array([17, 16]))
    return c.finish()


def test_1897_cut_depends_on_turn_order_and_foe_boost(initial):
    early = trigger(initial, 1, True)
    late = trigger(initial, 1, False)
    assert early.effect("less_heal")[1] == 2
    assert late.effect("less_heal")[1] == 3
    assert drink(late).hp[1, 0] == 375
    boosted = initial._replace(stages=initial.stages.at[1, 0].set(1))
    capped = trigger(boosted, 1, False)
    assert capped.effect("turn_damage_limit")[1] == 3
    assert drink(capped).hp[1, 0] == 500


def test_guiling_shuts_down_healing_for_both_teams(initial):
    s = trigger(initial, 2, False)
    assert s.effect("guiling").tolist() == [5, 5]
    assert not battle.legal_mask(s)[:, 6].any()
    assert drink(s).hp[1, 0] == 250


def test_failed_2093_is_owned_by_the_caster(initial):
    s = trigger(initial, 3, False)
    assert s.effect("drain_no_heal").tolist() == [3, 0]
    assert drink(s).hp[1, 0] == 250
    switch = jax.jit(engine._switch)
    assert drink(switch(s, jnp.array([11, 6]), jnp.bool_(True))).hp[1, 0] == 250
    assert drink(switch(s, jnp.array([6, 11]), jnp.bool_(True))).hp[1, 0] == 500
