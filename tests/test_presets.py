"""Exercise both offline presets using only their documented inputs."""

import hashlib
import json

import jax
import jax.numpy as jnp
import pytest

from seerjax import battle, pvp_6v6, rules
from seerjax.data import catalog, effect_catalog, public_rules


@pytest.mark.parametrize("engine", [rules.NATIVE, rules.OPENSEER_CORE], ids=["native", "core"])
def test_fixed_teams_switch_and_restart(engine):
    scenario = battle.load_scenario(rules.CALIBRATED, engine=engine)
    initial = battle.reset(42, size=2, rules=scenario)
    assert initial.ids.tolist() == [[32, 12], [3, 12]]
    assert initial.seen.tolist() == [[True, False]] * 2
    view = battle.observe(initial)
    switch = scenario.switch_start + 1
    assert view.need.all() and view.mask[:, switch].all()
    assert not view.mask[:, scenario.switch_start].any()

    result = jax.jit(battle.step)(initial, jnp.full(2, switch, jnp.int32))
    assert not result.invalid and result.state.round == 1
    assert result.state.active.tolist() == [1, 1]
    assert result.state.seen.all()
    fresh = battle.restart(result.state, 42)
    assert fresh.round == 0 and fresh.scenario is scenario
    assert jnp.array_equal(fresh.hp, initial.hp)
    assert jnp.array_equal(fresh.seen, initial.seen)


@pytest.fixture(scope="module")
def snapshots():
    """Skip absent external data, but let integrity failures in pinned files surface."""
    lock = json.loads(effect_catalog.LOCK.read_bytes())
    required = (
        catalog.LATEST,
        effect_catalog.DIRECTORY / f"{lock['sha256']}.json",
        public_rules.DIRECTORY / f"{lock['public_sha256']}.json",
        public_rules.DIRECTORY / f"{lock['souls_sha256']}.json",
    )
    if not all(path.is_file() for path in required):
        pytest.skip("Requires the pinned 6v6 snapshots described in docs/data.md")
    digest = effect_catalog.load()["catalog"]
    if not (catalog.STORE / f"{digest}.json").is_file():
        pytest.skip("Missing the catalog referenced by the 6v6 effect snapshot")
    if hashlib.sha256(catalog.LATEST.read_bytes()).hexdigest() != digest:
        pytest.skip("The selected catalog does not match the 6v6 effect snapshot")


def test_native_teams_respect_forced_leads(snapshots):
    match = pvp_6v6.Match(mode="unlimited", leads=(5000, 4930))
    scenario = battle.load_scenario(rules.PVP_6V6, match, engine=rules.NATIVE)
    assert scenario.metadata["inputs"]["pet_stats"]["source"] == "preset"
    state = battle.reset(17, rules=scenario)
    assert state.draft is None and state.present.all()
    for team, lead in zip(state.ids.tolist(), match.leads, strict=True):
        assert team[0] == lead and len(set(team)) == 6
    assert battle.legal_mask(state).any(-1).all()
    assert jnp.array_equal(battle.restart(state, 17).team, state.team)


def test_core_teams_start_in_private_squad_selection(snapshots):
    match = pvp_6v6.Match(mode="unlimited")
    scenario = battle.load_scenario(rules.PVP_6V6, match, engine=rules.OPENSEER_CORE)
    state = battle.reset(17, rules=scenario)
    assert not scenario.full and not scenario.book.openseer_extras and state.raw is None
    assert state.draft.stage == battle.bp.SQUAD and not state.present.any()
    view = battle.observe(state)
    assert view.mask.shape == (2, scenario.action_count)
    assert view.need.all() and not view.mask[:, -1].any()
    actions = view.mask.argmax(-1)
    draft = battle.bp.step(state.draft, actions, scenario.pool)
    selected = battle.bp.observe(draft, scenario)
    assert jnp.array_equal(selected.squad[:, 0], actions)
    assert (selected.ids[:, 0, 0] > 0).all()
    assert (selected.ids[:, 1] == -1).all()
