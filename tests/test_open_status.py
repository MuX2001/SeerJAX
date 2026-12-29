"""CUDA checks for OpenSeer action-phase status timing and random draws."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from seerjax import battle, rules
from seerjax.engine.battle import start
from seerjax.engine.context import Context
from seerjax.mechanics import open_status


@pytest.fixture(scope="module")
def state():
    scenario = battle.load_scenario(rules.CALIBRATED, engine=rules.OPENSEER)
    s = jax.jit(start)(jnp.uint32(1), scenario)
    return s._replace(status=jnp.zeros_like(s.status), effects=jnp.zeros_like(s.effects))


def test_dot_ticks_opponent_with_separate_rounding_and_survival_check(state):
    @jax.jit
    @jax.vmap
    def phase(hp, acting):
        c = Context(state)
        c.acting = jnp.arange(2) == acting
        c.hp = hp
        c.cap = jnp.array([1003, 1003])
        # Poison, frostbite, burn, bleed and parasitism on both seats.
        c.status = c.status.at[:, jnp.array([1, 2, 3, 4, 12])].set(1)
        open_status.before_action(c)
        return c.hp

    hp = jnp.array([[300, 900], [300, 375], [300, 376], [900, 300]])
    result = phase(hp, jnp.array([0, 0, 0, 1]))
    # Each eighth is 125. Parasitism gives 125 even when one HP remained,
    # but cannot trigger after a previous tick has already taken the last HP.
    np.testing.assert_array_equal(result, [[425, 320], [300, 0], [425, 0], [320, 425]])


def test_confusion_roll_is_once_per_affected_opponent_and_phase(state):
    @jax.jit
    @jax.vmap
    def phase(seed):
        c = Context(state)
        c.acting = jnp.array([True, False])
        c.hp = jnp.array([100, 100])
        c.status = c.status.at[1, 10].set(2)
        c.rng = rules.open_seed(seed)
        after, word = rules.open_draw(c.rng)
        open_status.before_action(c)
        first = c.hp
        c.acting = ~c.acting
        open_status.before_action(c)
        return first, c.hp, c.rng, after, rules.bounded(word, 100)

    first, second, cursor, expected, draws = phase(jnp.arange(128, dtype=jnp.uint32))
    assert (draws < 5).any() and (draws >= 5).any()
    np.testing.assert_array_equal(first[:, 1], jnp.where(draws < 5, 50, 100))
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(cursor, expected)


def test_silence_invalidates_fifth_and_attack_accuracy_modifiers_stack(state):
    @jax.jit
    def check(s):
        c = Context(s)
        c.slot = jnp.array([4, 3])
        c.attack = jnp.array([True, False])
        c.used = jnp.array([True, True])
        c.blocked = c.off
        c.aim = jnp.array([90.0, 90.0])
        c.status = c.status.at[:, jnp.array([10, 19, 25])].set(2)
        blind = open_status.before_hit(c)
        return c.blocked, c.aim, blind, c.rng

    blocked, aim, blind, rng = check(state)
    np.testing.assert_array_equal(blocked, [True, False])
    np.testing.assert_allclose(aim, [12.6, 90])
    assert not blind.any()
    np.testing.assert_array_equal(rng, state.rng)


def test_blind_and_daze_are_disjoint_and_preserve_other_blocks(state):
    @jax.jit
    @jax.vmap
    def check(seed, attack):
        c = Context(state)
        c.slot = jnp.array([0, 1])
        c.attack = jnp.array([attack, False])
        c.used = jnp.array([True, False])
        c.blocked = jnp.array([False, True])
        c.aim = jnp.array([100.0, 100.0])
        c.status = c.status.at[:, jnp.array([15, 18])].set(1)
        c.rng = rules.open_seed(seed)
        after, word = rules.open_draw(c.rng)
        blind = open_status.before_hit(c)
        return blind, c.blocked, c.rng, after, rules.bounded(word, 100) < 50

    seeds = jnp.arange(32, dtype=jnp.uint32)
    attacks = seeds % 2 == 0
    blind, blocked, cursor, after, proc = check(seeds, attacks)
    assert blind.any() and blocked[:, 0].any()
    np.testing.assert_array_equal(blind[:, 0], proc & attacks)
    np.testing.assert_array_equal(blocked[:, 0], proc & ~attacks)
    assert not blind[:, 1].any() and blocked[:, 1].all()
    np.testing.assert_array_equal(cursor, after)


def test_overclock_refills_only_selected_slot_and_bind_clamps_priority(state):
    @jax.jit
    def check(s):
        c = Context(s)
        c.priority = jnp.array([2, 2])
        c.acting = jnp.array([True, False])
        c.selected = ~c.off
        c.slot = jnp.array([1, 0])
        c.pp = jnp.zeros_like(c.pp)
        c.status = c.status.at[:, open_status.OVERCLOCK].set(1)
        c.status = c.status.at[1, open_status.BIND].set(2)
        open_status.refill(c)
        order = open_status.priority(c)
        open_status.end_turn(c)
        return order, c.pp, c.maximum[0, 1], c.status

    priority, pp, maximum, status = check(state)
    np.testing.assert_array_equal(priority, [3, 0])
    assert maximum > 0 and pp[0, 1] == maximum and pp.sum() == maximum
    assert (status[:, open_status.OVERCLOCK] == 0).all()
    assert ((status[:, open_status.PALSY] >= 1) & (status[:, open_status.PALSY] <= 2)).all()


def test_expiry_replaces_conditions_after_their_own_tick(state):
    @jax.jit
    def check(s):
        c = Context(s)
        c.status = c.status.at[0, jnp.array([16, 20, 13])].set(1)
        c.status = c.status.at[1, jnp.array([29, 33])].set(1)
        c.hp = jnp.array([250, 150])
        c.cap = jnp.array([800, 800])
        c.pp = jnp.zeros_like(c.pp)
        open_status.end_turn(c)
        return c.status, c.stage, c.hp, c.pp

    status, stages, hp, pp = check(state)
    np.testing.assert_array_equal(status[0, 1:4], [2, 2, 2])
    assert status[0].sum() == 6 and not status[1].any()
    np.testing.assert_array_equal(stages[0], [-1, 0, -1, 0, -1, -1])
    np.testing.assert_array_equal(hp, [250, 350])
    np.testing.assert_array_equal(pp[1], [2, 2, 2, 2, 0])


def test_host_fainting_stops_opposite_silence_tick(state):
    @jax.jit
    @jax.vmap
    def check(challenger):
        c = Context(state._replace(challenger=challenger))
        c.status = c.status.at[:, open_status.SILENCE].set(1)
        c.cap = jnp.array([800, 800])
        c.hp = jnp.array([100, 100])
        open_status.end_turn(c)
        return c.hp

    np.testing.assert_array_equal(check(jnp.array([0, 1])), [[100, 0], [0, 100]])


def test_curse_subtype_ticks_only_if_already_present(state):
    @jax.jit
    @jax.vmap
    def check(seed):
        def tick(existing):
            c = Context(state._replace(rng=rules.open_seed(seed)))
            c.status = c.status.at[0, 21].set(1).at[0, 22:25].set(existing)
            open_status.end_turn(c)
            return c.status[0, 22:25]

        return tick(0), tick(1)

    fresh, refreshed = check(jnp.arange(16, dtype=jnp.uint32))
    np.testing.assert_array_equal(fresh.sum(-1), jnp.full(16, 2))
    np.testing.assert_array_equal(fresh, 2 * refreshed)


def test_curse_damage_rounds_each_modifier_in_chain_order(state):
    @jax.jit
    def check(status):
        return open_status.attack_damage(jnp.array([101, 100]), jnp.array([0, 0]), status)

    # Weak curse rounds the removed half down, death curse then adds half.
    one = state.status.at[0, jnp.array([23, 24])].set(1)
    np.testing.assert_array_equal(check(one), [51, 150])
    np.testing.assert_array_equal(check(one.at[1, 23].set(1)), [76, 150])
    stacked = state.status.at[0, jnp.array([29, 36])].set(1).at[1, 11].set(2)
    np.testing.assert_array_equal(check(stacked), [393, 100])
