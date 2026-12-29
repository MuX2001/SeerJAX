"""Self-contained CUDA rule pack and batch environment tests."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from seerjax import battle, env, rules
from seerjax.engine import Build, Phase, Resistance, RuleBook, Source, TeamPool, compile_scenario
from seerjax.engine.context import Context


def register(book):
    book.fields("uses", persistent=True)
    book.fields("badge", "first", "last", team=True)
    book.fields("shielded", timed=True, public=True)

    @book.on(Phase.ENTER, Source.SOUL, 11)
    def soul(c, mask):
        c.grant("shielded", mask & c.entered, 2)

    @book.on(Phase.OPEN, Source.SUIT, 21)
    def suit(c, mask):
        c.set("badge", mask, 1)

    @book.on(Phase.PRIORITY, Source.TRAIT, 31)
    def advantage(c, mask):
        c.priority += mask

    @book.on(Phase.HIT, Source.EFFECT, 41)
    def damage(c):
        mask = c.hit & c.effect(41)
        c.deal(mask, c.arg(41), true=True)
        c.set("uses", mask, c.get("uses") + 1)

    @book.on(Phase.BATTLE_END)
    def order(c):
        c.set("first", ~c.off, c.first)
        c.set("last", ~c.off, c.last)


def compile_pack(*, soul=11):
    builds = [
        Build(
            i,
            soul,
            21,
            31,
            Resistance(5, 8, fixed_pct=35, percent_pct=25),
            1,
            (150, 20, 20, 20, 20, 20),
            (1, 2, 3, 4, 5),
        )
        for i in (10, 20)
    ]
    options = jnp.arange(2, dtype=jnp.int32).reshape(1, 1, 2, 1)
    pool = TeamPool(
        size=2,
        weight=jnp.ones((1, 2), jnp.float32),
        group=jnp.zeros((2, 2), jnp.int32),
        cap=jnp.full(2, 2, jnp.int32),
        excludes=jnp.eye(2, dtype=bool),
        options=options,
        probabilities=jnp.full_like(options, 100, jnp.float32),
        account=jnp.ones((2, 1), jnp.float32),
        tier=jnp.ones((2, 1), jnp.float32),
        lead=jnp.array([0, 1], jnp.int32),
    )
    moves = [
        {
            "id": i,
            "type": 1,
            "category": 4,
            "power": 0,
            "priority": 2,
            "max_pp": 4,
            "accuracy": 100,
            "must_hit": True,
            "effects": [(41, [i * 50])],
        }
        for i in range(1, 6)
    ]
    moves[-1]["effects"].append((99, [1]))
    return compile_scenario(
        pool=pool,
        builds=builds,
        moves=moves,
        elements=[1],
        relations=jnp.ones((1, 1, 2)),
        registrations=[register],
        round_limit=8,
    )


def test_independent_pack_lifetimes_and_replacement():
    scenario = compile_pack()
    assert scenario.metadata["unsupported"] == {5: [99]}
    assert len(scenario.book.bindings[41]) == 4
    for table in (scenario.moves, scenario.builds, scenario.relations, scenario.resistances):
        assert isinstance(table, jax.Array) and table.devices() == {jax.devices()[0]}
    start = battle.reset(11, 2, rules=scenario)
    assert not battle.legal_mask(start)[:, 4].any()
    assert (start.ids[:, 0] == jnp.array([10, 20])).all()
    step = jax.jit(battle.step)
    blocked = step(start, jnp.array([4, 5]))
    assert blocked.invalid and blocked.state.round == 0 and not blocked.rewards.any()

    def play(s, a, b):
        t = step(s, jnp.array([a, b]))
        assert not t.invalid
        return t.state

    a = play(start, 0, 5)
    assert a.hp[1, 0] == 100 and a.last[0, 1] == 3
    assert a.effect("first").tolist() == [1, 0]
    assert a.effect("last").tolist() == [0, 0]
    joint = play(start, 0, 0)
    assert joint.effect("first").sum() == joint.effect("last").sum() == 1
    assert (joint.effect("first") != joint.effect("last")).all()
    switched = play(start, 8, 0)
    assert switched.effect("first").tolist() == [0, 1]
    assert switched.hp[0, 1] == 100
    assert a.effect("uses")[0] == 1 and a.effect("shielded")[0] == 1
    b = play(a, 8, 5)
    assert b.effect("uses")[0] == 0 and b.effect("badge")[0] == 1
    assert b.effect("shielded")[1] == 0
    c = play(b, 7, 5)
    assert c.effect("uses")[0] == 1
    knocked = play(c, 2, 5)
    assert knocked.pending[1] and not knocked.pending[0]
    assert battle.observe(knocked).need.tolist() == [False, True]
    replaced = play(knocked, 5, 8)
    assert replaced.round == knocked.round and replaced.active[1] == 1
    assert replaced.effect("shielded")[1] == 2
    final = step(replaced, jnp.array([3, 5]))
    assert final.state.done and final.rewards.tolist() == [1.0, -1.0]
    assert step(final.state, jnp.array([5, 5])).invalid


def test_restarts_preserve_live_lanes_and_terminal_transitions():
    scenario = compile_pack()
    # Uneven batch, including the last lane, with seeds that wrap on restart.
    batch = 73
    start = jax.jit(lambda seed: env.reset(scenario, seed, batch, history=True))
    initial = start(jnp.uint32(0xFFFFFFDA))
    seeds = initial.seeds
    fresh = start(seeds[0] + jnp.uint32(env.RESET_INCREMENT)).state
    history = jax.tree.map(jnp.ones_like, initial.history)
    actions = jnp.broadcast_to(jnp.array([2, 5], jnp.int32), (batch, 2))
    advance = jax.jit(env.step)
    for count in (0, 1, 2, 18, 19, 20, 38, 39, batch):
        done = (jnp.arange(batch) + 1) * 7 % batch < count
        selected = np.asarray(done)
        state = initial.state._replace(round=jnp.where(done, scenario.round_limit - 1, 0))
        arena = env.Arena(state, seeds, history)
        nxt, tr = advance(arena, actions)
        np.testing.assert_array_equal(tr.state.done, done)
        np.testing.assert_array_equal(tr.rewards[:, 0], done.astype(jnp.float32))
        np.testing.assert_array_equal(nxt.seeds, seeds + done * jnp.uint32(env.RESET_INCREMENT))
        assert not tr.invalid.any() and not nxt.state.done.any()
        assert nxt.state.scenario is scenario
        for new, final, reset in zip(
            jax.tree.leaves(nxt.state),
            jax.tree.leaves(tr.state),
            jax.tree.leaves(fresh),
            strict=True,
        ):
            np.testing.assert_array_equal(np.asarray(new)[selected], np.asarray(reset)[selected])
            np.testing.assert_array_equal(np.asarray(new)[~selected], np.asarray(final)[~selected])
        np.testing.assert_array_equal(nxt.history.turns[:, 0, -1, 0], ~done)
        assert not np.asarray(nxt.history.ids)[selected].any()


def test_diagnostic_errors_and_freeze():
    with pytest.raises(ValueError, match="unregistered SOUL"):
        compile_pack(soul=12)
    book = RuleBook()
    with pytest.raises(ValueError, match="duplicate"):
        book.fields("x", "x")
    with pytest.raises(ValueError, match="repeated skill"):
        book.bind_moves([{"id": 1, "effects": [(41, []), (41, [])]}])
    frozen = compile_pack().book
    with pytest.raises(RuntimeError):
        frozen.fields("late")
    with pytest.raises(ValueError):
        frozen.bind_moves([])
    with pytest.raises(ValueError):
        battle.reset(0, 6, rules=compile_pack())


def test_reject_invalid_team_tables_before_sampling():
    pool = compile_pack().pool
    with pytest.raises(ValueError, match="CUDA table"):
        replace(pool, weight=np.ones((1, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="Invalid sampling weights"):
        replace(pool, weight=pool.weight.at[0, 0].set(jnp.nan))
    with pytest.raises(ValueError, match="symmetric exclusions"):
        replace(pool, excludes=pool.excludes.at[0, 1].set(True))
    with pytest.raises(ValueError, match="Invalid lead"):
        replace(pool, lead=jnp.array([-2, 0], jnp.int32))
    with pytest.raises(ValueError, match="empty account"):
        replace(pool, tier=pool.tier.at[1].set(0))
    with pytest.raises(ValueError, match="missing build"):
        replace(pool, probabilities=pool.probabilities.at[0, 0, 1, 0].set(99))


def test_no_cpu_fallback(monkeypatch):
    class CPU:
        platform = "cpu"

    scenario = compile_pack()
    monkeypatch.setattr(jax, "devices", lambda: [CPU()])
    with pytest.raises(RuntimeError, match="requires NVIDIA CUDA"):
        battle.reset(1, 2, rules=scenario)
    with pytest.raises(RuntimeError, match="requires NVIDIA CUDA"):
        compile_pack()
    with pytest.raises(RuntimeError, match="requires NVIDIA CUDA"):
        env.reset(scenario, 1, 1)


def test_sample_slots_draws_only_for_partial_selection():
    c = Context(battle.reset(42, 2, rules=compile_pack()))
    before = c.rng
    eligible = jnp.array([[1, 1, 0, 0, 0], [1, 0, 1, 1, 1]], bool)
    all_or_none = c.sample_slots(eligible, jnp.array([5, 0]))
    np.testing.assert_array_equal(all_or_none, eligible & jnp.array([[True], [False]]))
    assert c.rng == before
    selection = c.sample_slots(eligible, jnp.array([1, 3]))
    np.testing.assert_array_equal(selection.sum(-1), [1, 3])
    assert not (selection & ~eligible).any() and c.rng != before


def test_batch_inputs():
    pack = compile_pack()
    with pytest.raises(ValueError, match="batch"):
        env.reset(pack, 0, 0)
    with pytest.raises(ValueError, match="seed"):
        env.reset(pack, -1, 1)
    with pytest.raises(ValueError, match="seed"):
        env.reset(pack, jnp.uint32([1]), 1)
    arena = env.reset(pack, 10, 1)
    for bad in (jnp.zeros((2,), jnp.int32), jnp.zeros((1, 2))):
        with pytest.raises(ValueError, match="actions"):
            env.step(arena, bad)


def test_calibrated_batch_views_and_device():
    pack = battle.load_scenario(rules.CALIBRATED)
    batch = 3
    arena = env.reset(pack, seed=123, batch=batch, history=True)
    structured = jax.jit(env.observe)(arena)
    compact = jax.jit(env.observe)(arena._replace(history=None))
    assert compact.features.shape[:2] == (batch, 2)
    assert compact.mask.shape == (batch, 2, pack.action_count)
    assert compact.need.shape == (batch, 2)
    np.testing.assert_array_equal(compact.mask, structured.mask)
    np.testing.assert_array_equal(compact.need, structured.need)
    assert not structured.history.any()
    assert not structured.history_ids.any()
    actions = compact.mask.argmax(-1)
    compiled = jax.jit(env.step).lower(arena, actions).compile()
    with jax.transfer_guard("disallow_explicit"):
        nxt, tr = jax.block_until_ready(compiled(arena, actions))
    device = jax.devices()[0]
    assert device.platform == "gpu" and "NVIDIA" in device.device_kind
    assert all(leaf.devices() == {device} for leaf in jax.tree.leaves((nxt, tr)))
    assert not tr.invalid.any()
    assert nxt.history.turns[:, :, -1, 0].all()
