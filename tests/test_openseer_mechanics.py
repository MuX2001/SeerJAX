"""Local mechanism regressions from the OpenSeer fidelity audit.

These use fixed JAX fixtures and the public move table. The audit documents
which OpenSeer outcomes disagreed with play, particularly K3, K4, W0 and X0.
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from seerjax import battle, rules
from seerjax.data import effect_catalog, public_rules
from seerjax.engine import Build, FixedTeams, Phase, Resistance
from seerjax.engine import battle as engine
from seerjax.engine.context import Context
from seerjax.mechanics import compile_pvp
from seerjax.mechanics.equipment import YINGYI

_digest = json.loads(effect_catalog.LOCK.read_bytes())["public_sha256"]
pytestmark = pytest.mark.skipif(
    not (public_rules.DIRECTORY / f"{_digest}.json").is_file(),
    reason="Requires the pinned public move table",
)


@pytest.fixture(scope="module", params=(rules.OPENSEER_CORE, rules.OPENSEER))
def scenario(request):
    version = request.param

    def fighter(species, soul, moves, speed=599, hp=1045):
        return Build(
            species,
            soul,
            YINGYI,
            None,
            Resistance(5, 8),
            8,
            (hp, 180, 200, 180, 200, speed),
            moves,
        )

    builds = (
        fighter(32, None, (20001,)),
        fighter(4685, 1888 if version.openseer_extras else None, (20001, 28906), 588, 8000),
        fighter(4853, 2038, (29215, 29216)),
        fighter(4853, 2038, (29216, 29215)),
        fighter(4951, 2151, (38570, 20001)),
        fighter(4950, 2149, (38567,)),
        fighter(4872, 2059, (29267, 29269, 20001), 464),
        fighter(4872, 2059, (29268, 29269, 20001), 464),
        fighter(3900, None, (28906, 20001), 470),
        fighter(2512, 306 if version.openseer_extras else None, (20001,)),
        fighter(3074, None, (20001,)),
        fighter(2520, None, (20001,)),
        fighter(3901, 1844, (20001,)),
    )
    catalog = public_rules.load_public()
    ids = sorted({mid for b in builds for mid in b.moves})
    data = {
        "types": catalog["types"],
        "relations": catalog["relations"],
        "elements": {b.species: b.element for b in builds},
        "moves": [catalog["skills"][str(mid)] for mid in ids],
    }
    return compile_pvp(
        engine=version,
        pool=FixedTeams(jnp.array([[0, 2], [1, 0]], jnp.int32)),
        builds=builds,
        data=data,
        reserve=((), ()),
        inputs={},
    )


@pytest.fixture(scope="module")
def games(scenario):
    # A single scan per version. All lanes face the same high-HP defender.
    def run(own, commands):
        team = jnp.stack((own, jnp.array([1, 0])))
        state = engine.start(jnp.uint32(17), scenario, team)

        def step(s, action):
            tr = battle.step(s, jnp.stack((action, 0)))
            return tr.state, tr

        return jax.lax.scan(step, state, commands)[1]

    swap = battle.actions.OPEN_SWITCH + 1
    cases = {
        "K3": ([0, 2], [swap, 0, 0, 0, 0]),
        "K4": ([0, 3], [swap, 0, 0, 0, 0]),
        "manual": ([2, 0], [0, 0, 0, 0, 0]),
        "W0": ([4, 0], [0, 0, 0, 1, 1]),
        "D0": ([5, 0], [0, 0, 0, 0, 0]),
        "D1": ([0, 5], [swap, 0, battle.actions.OPEN_SWITCH, 0, 0]),
        "X0": ([6, 0], [2, 2, 2, 2, 1]),
        "X1": ([7, 0], [2, 2, 2, 2, 1]),
    }
    teams, commands = zip(*cases.values(), strict=True)
    result = jax.jit(jax.vmap(run))(jnp.array(teams), jnp.array(commands))
    assert not result.invalid.any()
    return {name: jax.tree.map(lambda x, i=i: x[i], result.state) for i, name in enumerate(cases)}


def test_entry_lyric_timing_and_cost(scenario, games):
    k3, k4 = games["K3"], games["K4"]
    extras = scenario.book.openseer_extras
    assert int(k3.last[0, 0, 0]) == 29215 and int(k4.last[0, 0, 0]) == 29216
    assert int(k3.effect("verse_2")[0, 0]) == int(k4.effect("verse_3")[0, 0]) == 1
    assert int(k3.pp[0, 0, 1, 0]) == (4 if extras else 5)
    assert int(k4.pp[0, 0, 1, 0]) == 4
    np.testing.assert_array_equal(k4.stages[0, 0], [2 if extras else 1] * 6)
    assert int(games["manual"].pp[0, 0, 0, 0]) == 4


def test_recovery_counts_present_families_once(scenario):
    @jax.jit
    @jax.vmap
    def run(other, vanished):
        team = jnp.array([[9, other], [1, 0]])
        state = engine.start(jnp.uint32(1), scenario, team)
        state = state._replace(
            hp=state.hp.at[0, 0].set(500),
            vanished=state.vanished.at[0, 1].set(vanished),
        )
        # No attacks or healing potions. Evaluate only the end-of-turn hooks.
        state, plan = engine._plan(state, jnp.array([battle.actions.PASS, battle.actions.PASS]))
        c = engine._end_context(state, state.last, plan)
        scenario.book.emit(Phase.END, c)
        return c.hp[0]

    result = run(jnp.array([10, 11, 11]), jnp.array([False, False, True]))
    expected = [515, 530, 515] if scenario.book.openseer_extras else [500] * 3
    np.testing.assert_array_equal(result, expected)


def test_lethal_hook_runs_on_newly_fallen_fighters_only(scenario):
    @jax.jit
    def check(seed):
        s = engine.start(seed, scenario, jnp.array([[12, 0], [1, 0]]))
        s = s._replace(effects=s.effects.at[:, scenario.book.slots["revive"]].set(1))
        if scenario.book.openseer_extras:
            # Immediately after the second action, HP is already zero in s.
            c = Context(s._replace(hp=s.hp.at[0, 0].set(0)))
            c.acting = jnp.array([False, True])
            engine._death_point(c, 1, jnp.bool_(True))
            revived = c.hp
            # Seat 1 died earlier. Only seat 0 can now consume its revive.
            c = Context(s._replace(hp=s.hp.at[1, 0].set(0)))
            living = c.hp > 0
            c.acting = ~c.off
            c.hp = c.zero
            engine._death_point(c, 1, living)
            return revived, c.hp, c.get("revive")
        c = Context(s)
        c.hp = c.hp.at[0].set(0)
        c.acting = jnp.array([False, True])
        c.lethal = c.hp <= 0
        scenario.book.emit(Phase.LETHAL, c)
        return c.hp, None, c.get("revive")

    revived, later, remaining = check(jnp.uint32(1))
    np.testing.assert_array_equal(revived, [1045, 8000])
    if scenario.book.openseer_extras:
        np.testing.assert_array_equal(later, [1045, 0])
    np.testing.assert_array_equal(remaining, [0, 1])


def test_entry_selects_before_restoring_empty_slot(scenario):
    @jax.jit
    def action(seed):
        state = engine.start(seed, scenario)
        state = state._replace(
            pp=state.pp.at[0, 1, 0].set(0),
            effects=state.effects.at[1, scenario.book.slots["exposed"]].set(1),
        )
        moves = jnp.array([battle.actions.OPEN_SWITCH + 1, 0])
        entered = engine._switch(state, moves, jnp.bool_(True))
        _, plan = engine._plan(entered, moves)
        return entered.pp[0, 1, 0], plan.eligible[0]

    pp, auto = action(jnp.uint32(2))
    assert int(pp) == 5 and not auto


def test_attack_count_and_attribute_control(scenario, games):
    wind = games["W0"]
    caps = 1045 + wind.effect("bonus_hp")[:, 0]
    expected = [1045] * 5 if scenario.book.openseer_extras else [1404, 1524, 1644, 1644, 1644]
    np.testing.assert_array_equal(caps, expected)


def test_weapon_damage_depends_on_lead_role(games):
    assert games["D0"].last[0, 0, 0] == games["D1"].last[1, 0, 0] == 38567
    assert games["D0"].last[0, 1, 2] > 0
    assert games["D1"].last[1, 1, 2] == 0


def test_web_countdown_and_transformed_initiative(scenario, games):
    for key, form in (("X0", 3), ("X1", 2)):
        state = games[key]
        np.testing.assert_array_equal(state.effect("window")[:, 0], [3, 2, 1, 0, 0])
        np.testing.assert_array_equal(state.effect("form")[:, 0], [0, 0, 0, form, form])
    if scenario.book.openseer_extras:
        assert 1888 in scenario.metadata["inactive_souls"]
    assert games["X0"].last[4, 0, 1] == int(scenario.book.openseer_extras)
    assert games["X1"].last[4, 0, 1] == 0


def test_priority_reads_chosen_pp_before_cost(scenario):
    @jax.jit
    @jax.vmap
    def order(pp):
        state = engine.start(jnp.uint32(17), scenario, jnp.array([[8, 0], [1, 0]]))
        state = state._replace(pp=state.pp.at[0, 0, :2].set(pp))
        _, plan = engine._plan(state, jnp.array([0, 1]))
        return plan.priority[0], plan.execute_first

    priority, first = order(jnp.array([[5, 40], [4, 40], [5, 35]]))
    np.testing.assert_array_equal(priority, [3, 4, 3])
    np.testing.assert_array_equal(first, [1, 0, 1])
