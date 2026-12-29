"""OpenSeer 9417bbca arithmetic boundaries on CUDA, independent of the roster."""

import jax
import jax.numpy as jnp
import numpy as np

from seerjax.engine import open_math


def test_initial_damage_rounds_before_spread_critical_and_multi_hit():
    # Level 100, power 100, attack 101 and defense 99 at +1 become 151/148.
    # With STAB the first hit truncates to 131, then 111 at roll 217.
    # A critical ignores +1 defense: 195 -> 165 -> 107 after 35% resistance.
    values = jax.jit(open_math.damage)(
        jnp.array([100, 100, 127, 150, 120, 100]),
        jnp.array([101, 101, 555, 510, 601, 1]),
        jnp.array([99, 99, 443, 460, 454, 800]),
        jnp.array([1, 1, -1, 0, 1, -6]),
        jnp.array([1, 1, -1, 0, 1, 6]),
        jnp.array([100, 100, 63, 100, 75, 100]),
        jnp.array([1.5, 1.5, 1.25, 0.75, 1.0, 0.5]),
        jnp.array([217, 217, 234, 217, 255, 217]),
        jnp.array([False, True, True, True, False, False]),
        jnp.array([0, 35, 18, 35, 0, 0]),
        jnp.array([2, 2, 5, 3, 1, 1]),
    )
    assert values.dtype == jnp.int32
    np.testing.assert_array_equal(values, [222, 428, 2010, 348, 180, 0])


def test_zero_power_exception_and_type_immunity():
    values = jax.jit(open_math.damage)(
        jnp.array([-1, 0, 0, 100, 100]),
        100,
        100,
        0,
        0,
        100,
        jnp.array([1.5, 1.5, 1.5, 0, 1]),
        255,
        False,
        0,
        0,
        allow_zero=jnp.array([True, False, True, False, False]),
    )
    np.testing.assert_array_equal(values, [0, 0, 3, 0, 86])


def test_critical_only_clears_positive_corresponding_defense():
    stages = jnp.array([[6, 5, 4, -3, 2, 1], [1, 2, 3, 4, 5, 6]])
    reset = jax.jit(open_math.critical_stages)
    result = reset(stages, jnp.array([True, True]), jnp.array([True, False]))
    np.testing.assert_array_equal(result, [[6, 5, 4, -3, 2, 1], [1, 0, 3, 4, 5, 6]])
    result = reset(stages, jnp.array([True, False]), jnp.array([False, True]))
    np.testing.assert_array_equal(result, [[6, 5, 4, -3, 2, 1], [1, 2, 3, 0, 5, 6]])


def test_reductions_truncate_each_removed_portion():
    damage = jnp.array([5, 11, 14, 100000001])
    result = jax.jit(open_math.cut)(damage, jnp.array([10, 150, 25, 90]))
    np.testing.assert_array_equal(result, [5, 0, 11, 10000001])


def test_accuracy_stages_and_basis_point_threshold():
    accuracy = jax.jit(open_math.accuracy)
    rate = accuracy(100, jnp.arange(-6, 7))
    np.testing.assert_allclose(rate, [25, 35, 45, 55, 70, 85, 100, 150, 200, 250, 300, 350, 400])
    result = jax.jit(open_math.hit)(
        accuracy(jnp.array([99, 99, 0, 100, 100]), jnp.array([-6, -6, 0, 1, 0])),
        jnp.array([False, False, True, False, False]),
        jnp.array([False, False, True, True, False]),
        jnp.array([2474, 2475, 9999, 0, 9999]),
    )
    np.testing.assert_array_equal(result, [True, False, True, False, True])


def test_initiative_reserves_a_random_draw_only_for_unforced_true_ties():
    skill = jnp.array([[0, 0], [1, 0], [0, 1]] + [[1, 1]] * 7, bool)
    prio = jnp.array(
        [[0, 3], [0, 2], [2, 0], [0, 5], [0, 2], [8, -1], [2, 2], [1, 1], [2, 2], [140, 150]]
    )
    speed = jnp.array([[2, 2]] * 5 + [[1, 100000], [1, 2], [2, 2], [2, 2], [3, 2]])
    tiers = jnp.array([[0, 0]] * 3 + [[1, 1], [1, 2]] + [[0, 0]] * 5)
    first, random = jax.jit(jax.vmap(open_math.initiative))(
        skill, prio, speed, tiers, jnp.ones(10, jnp.int32), jnp.arange(10) % 2
    )
    np.testing.assert_array_equal(first, [1, 0, 1, 0, 0, 0, 1, 1, 0, 0])
    np.testing.assert_array_equal(random, [0] * 7 + [1, 1, 0])
