"""Integration of the GPU rule graph, policy-facing state and draft handoff."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from seerjax import battle, rules
from seerjax.data.paths import JAX_DATA
from seerjax.engine import bp, potions
from seerjax.engine.battle import step_observed


@pytest.fixture(scope="module", autouse=True)
def require_data():
    if not (JAX_DATA / ("openseer-" + rules.OPENSEER_REVISION[:8]) / "graph.json").exists():
        pytest.skip("Requires the frozen rule graph")


@pytest.fixture(scope="module")
def sc():
    return battle.load_scenario(rules.PVP_6V6, engine=rules.OPENSEER)


def test_switch_controls_full_graph(sc):
    assert sc.full
    assert sc.metadata["full"]
    assert sc.metadata["draft"]["action_count"] == sc.action_count
    assert sc.metadata["draft"]["stop"] == sc.action_count - 1
    assert sc.metadata["moves"] == 20417
    assert len(sc.metadata["bindings"]) == 1953


def test_mixed_draft_and_battle(sc):
    from seerjax.full.observations import observe

    @jax.jit
    def run(seeds):
        states = jax.vmap(lambda seed: battle.reset(seed, rules=sc))(seeds)

        def tick(s, _):
            m = jax.vmap(battle.legal_mask)(s)
            stop = (jnp.arange(len(seeds))[:, None] == 0) & s.drafting[:, None] & m[:, :, -1]
            actions = jnp.where(stop, sc.action_count - 1, m.argmax(-1))
            tr = step_observed(s, actions, m)
            return tr.state, (tr.invalid & ~s.done, tr.rewards, tr.state.draft.stage)

        return jax.lax.scan(tick, states, None, length=bp.STEPS)

    state, (invalid, rewards, stages) = run(jnp.arange(17, 19, dtype=jnp.uint32))
    assert not invalid.any()
    assert not rewards[:, 1].any()
    assert ((stages[:, 0] == bp.BATTLE) & (stages[:, 1] < bp.BATTLE)).any()
    assert state.present.sum(-1).tolist() == [[1, 1], [6, 6]]
    assert state.round[1] == 0
    assert state.raw.any()
    assert state.ids.shape == (2, 2, 6)
    opening = jax.tree.map(lambda x: x[1], state)
    view = jax.jit(observe)(opening)
    compact = jax.jit(battle.observe)(opening)
    np.testing.assert_array_equal(view.mask, compact.mask[:, :18])
    assert not compact.mask[:, 18:].any()
    np.testing.assert_allclose(
        view.g[:, jnp.r_[39:43, 47:51, 56:62]], potions.observe(opening), atol=1e-6
    )
    np.testing.assert_array_equal(opening.stats[:, :, 0], jnp.rint(view.pet[:, 0, :, 7] * 1000))
    np.testing.assert_array_equal(opening.hp, jnp.rint(view.pet[:, 0, :, 6] * 1000))
    assert (opening.hp[:, 0] > 0).all()


def test_explicit_teams_and_invalid_transition(sc):
    from seerjax.full.scenario import from_specs

    fixed = from_specs(sc.specs[:4].reshape(2, 2, 36), pots=1, item_count=5, round_limit=1)

    @jax.jit
    def play(seed):
        s = battle.reset(seed, 2, rules=fixed)
        bad = battle.step(s, jnp.array([-1, 19]))
        tr = battle.step(s, jnp.array([16, 16]))
        return s, bad, tr, battle.step(tr.state, jnp.array([0, 0]))

    initial, bad, tr, after = play(jnp.uint32(991))
    assert initial.draft is None and not initial.done
    assert bad.invalid and not bad.rewards.any()
    np.testing.assert_array_equal(initial.raw, bad.state.raw)
    assert tr.state.done and tr.state.round == 1
    assert not tr.invalid and tr.rewards.sum() == 0
    assert (tr.state.potions[:, 4] == 98).all()
    assert after.invalid and not after.rewards.any()
    np.testing.assert_array_equal(after.state.raw, tr.state.raw)


def test_custom_warehouse_and_nested_map():
    from seerjax.full.scenario import from_warehouse

    sc = from_warehouse([{"pet": 5000}, {"pet": 4766}], mode="unlimited", pots=1)

    def reset(seed):
        state = battle.reset(seed, rules=sc)
        return battle.step(state, jnp.array([0, 1])).state

    many = jax.jit(jax.vmap(jax.vmap(reset)))
    s = many(jnp.arange(6, dtype=jnp.uint32).reshape(2, 3))
    assert s.raw.shape[:2] == (2, 3)
    assert (s.draft.choices[:, :, :, 0] == jnp.array([0, 1])).all()


def test_static_options_apply_before_opening_and_reward(sc):
    from seerjax.full.battle import _potential
    from seerjax.full.observations import _reader
    from seerjax.full.program import Options
    from seerjax.full.scenario import from_specs

    opts = Options(
        allow_pass=True,
        det=True,
        status_turns=(4, 5),
        retreat=1,
        crit_res_def=False,
        w_win=2,
        w_hp=0.5,
        w_ko=0.25,
    )
    fixed = from_specs(sc.specs[:4].reshape(2, 2, 36), options=opts)

    @jax.jit
    def check(seed):
        s = battle.reset(seed, 2, rules=fixed)
        layout = fixed.program.meta["layout"]
        get = _reader(s.raw, layout["Cfg"], jnp.int32(layout["B"]["cfg"]))
        cfg = jnp.array(
            [
                get("allow_pass"),
                get("det"),
                get("crit_res_def"),
                get("st_min", jnp.int16),
                get("st_max", jnp.int16),
            ]
        )
        a = battle.step(s, jnp.array([11, 11]))
        b = battle.step(a.state, jnp.array([15, 11]))
        return (
            cfg,
            a.invalid | b.invalid,
            b.state.outcome,
            (a.rewards + b.rewards),
            _potential(b.state) - _potential(s),
        )

    cfg, invalid, outcome, reward, diff = check(jnp.uint32(10))
    assert cfg.tolist() == [1, 1, 0, 4, 5] and not invalid
    assert outcome == -1
    np.testing.assert_allclose(reward, jnp.array([1, -1]) * (-2 + diff), atol=1e-6)
    assert sc.options == Options()
    with pytest.raises(ValueError):
        Options(status_turns=(4, 2))


def test_voluntary_entry_can_resolve_a_move():
    # 4853 uses slot zero upon voluntary entry, despite the switch command.
    from seerjax.full.program import Options
    from seerjax.full.scenario import from_specs

    specs = jnp.zeros((2, 2, 36), jnp.int32).at[..., 0].set(jnp.array([[4766, 4853], [4766, 4853]]))
    fixed = from_specs(specs, options=Options(allow_pass=True, det=True))

    @jax.jit
    def enter(seed):
        s = battle.reset(seed, 2, rules=fixed)
        tr = battle.step(s, jnp.array([6, 11]))
        return tr.invalid, tr.state.active, tr.state.last[:, 0], fixed.move(s.rows[0, 1, 13])[0]

    invalid, active, moves, expected = enter(jnp.uint32(11))
    assert not invalid and active.tolist() == [1, 0]
    assert expected != 0 and moves.tolist() == [int(expected), 0]
