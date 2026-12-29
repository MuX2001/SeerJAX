"""OpenSeer fx_b4.cpp 2553, including the draft and no-draft count sources."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from seerjax import rules
from seerjax.engine import Build, FixedTeams, Phase, Resistance, battle, bp, compile_scenario
from seerjax.engine.context import Context
from seerjax.mechanics import registrations, sparring_skills, sparring_souls


@pytest.fixture(scope="module")
def state():
    # Six king builds with different soul marks and one ordinary fighter.
    souls = (2121, 1825, 2072, 1932, 2051, 2093, None)
    builds = [
        Build(
            i + 1,
            soul,
            0,
            None,
            Resistance(0, 0),
            1,
            (900, 200, 200, 200, 200, 200),
            (1,),
            king=i < 6,
        )
        for i, soul in enumerate(souls)
    ]
    move = {
        "id": 1,
        "type": 1,
        "category": 4,
        "power": 0,
        "priority": 0,
        "max_pp": 5,
        "accuracy": 100,
        "must_hit": True,
        "effects": [(2553, ())],
    }
    scenario = compile_scenario(
        engine=rules.OPENSEER,
        pool=FixedTeams(jnp.array([[0, 1, 2, 3, 4, 5], [6] * 6], jnp.int32)),
        builds=builds,
        moves=[move],
        elements=[1],
        relations=jnp.ones((1, 1, 2)),
        registrations=(*registrations(), sparring_souls.register, sparring_skills.register),
    )
    s = jax.jit(lambda seed: battle.start(seed, scenario))(jnp.uint32(1))
    return s._replace(hp=s.hp.at[0, 1:].set(90), pp=s.pp.at[0, 1:, 0].set(1))


@jax.jit
def crown(s):
    c = Context(s)
    c.hit, c.move = jnp.array([True, False]), jnp.array([1, 0])
    c.rules.book.emit(Phase.HIT, c)
    return c.finish()


@jax.jit
def draft(team, unselected):
    extra = jnp.where(jnp.arange(6) < unselected, 0, 6)
    squad = jnp.concatenate((team, jnp.stack((extra, jnp.full_like(extra, 6)))), axis=1)
    slots = jnp.arange(12)
    d = bp.empty(SimpleNamespace(cap=jnp.ones(7, jnp.int32)))
    return d._replace(
        squad=squad,
        order=jnp.broadcast_to(jnp.where(slots < 6, slots, -1), squad.shape),
        banned=jnp.broadcast_to((slots >= 6) & (slots < 9), squad.shape),
    )


@pytest.mark.parametrize("unselected", [0, 3, 4, 5])
def test_crown_counts_banned_and_unselected_kings_instead_of_the_bench(state, unselected):
    d = draft(state.team, unselected)
    s = crown(state._replace(draft=d))
    np.testing.assert_array_equal(s.hp[0], [int(unselected >= 5)] + [900] * 5)
    np.testing.assert_array_equal(s.pp[0, 1:, 0], [5] * 5)
    np.testing.assert_array_equal(s.effect("block_next"), [0, 1])
    assert s.effect("thunderbolts")[0] == (6 if unselected >= 4 else 1)
    for slot, (key, n) in enumerate(
        (("jasmine", 3), ("serenity", 5), ("tide", 8), ("sundial", 5), ("fire_scar", 3)), 1
    ):
        assert s.memory[0, slot, s.scenario.book.persistent.index(key)] == (
            n if unselected >= 4 else 0
        )


def test_no_draft_counts_only_living_unseen_bench_kings_and_respects_one_use(state):
    s = crown(state)
    assert s.hp[0, 0] == 1
    used = crown(s._replace(hp=s.hp.at[0, 0].set(100).at[0, 1].set(75)))
    np.testing.assert_array_equal(used.hp[0, :2], [100, 75])
    marked = crown(
        state._replace(
            seen=state.seen.at[0, 1].set(True),
            draft=bp.empty(SimpleNamespace(cap=jnp.ones(7, jnp.int32))),
        )
    )
    assert marked.hp[0, 0] == 0 and marked.effect("thunderbolts")[0] == 6
    depleted = crown(state._replace(hp=state.hp.at[0, 1].set(0), team=state.team.at[0, 2].set(6)))
    assert depleted.effect("thunderbolts")[0] == 1
    np.testing.assert_array_equal(depleted.hp[0, :3], [0, 0, 90])
    np.testing.assert_array_equal(depleted.pp[0, 1:3, 0], [1, 1])


def test_crowned_marks_survive_switches(state):
    @jax.jit
    def switch(s, slot):
        return battle._switch(s, jnp.array([5 + slot, 0]), jnp.bool_(True))

    s = switch(crown(state), 2)
    assert s.effect("serenity")[0] == 5
    s = switch(s, 3)
    assert s.effect("tide")[0] == 8
    s = switch(s, 0)
    assert s.effect("thunderbolts")[0] == 6
    assert s.effect("kings_used")[0] == 1
