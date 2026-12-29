"""CUDA checks for simultaneous decisions in the OpenSeer match protocol."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from seerjax.engine import bp
from seerjax.engine.sampling import Warehouse


def _pool():
    box = Warehouse(
        jnp.arange(24, dtype=jnp.int32).reshape(2, 12, 1),
        jnp.broadcast_to(jnp.arange(12), (2, 12)),
        jnp.zeros((2, 12), jnp.int32),
        jnp.ones((2, 1), bool),
    )
    return SimpleNamespace(
        box=box,
        wild=False,
        cap=jnp.full(12, 12),
        excludes=jnp.eye(12, dtype=bool),
        group=jnp.zeros((12, 12), jnp.int32),
    )


POOL = _pool()
STOP = POOL.box.action_count - 1


STEP = jax.jit(lambda d, a: bp.step(d, a, POOL))
MASK = jax.jit(lambda d: bp.mask(d, POOL))
OBSERVE = jax.jit(lambda d, ids: bp.observe(d, SimpleNamespace(builds=ids[:, None], pool=POOL)))
RESULT = jax.jit(bp.result)


@jax.jit
def initial():
    def add(d, i):
        return bp.step(d, jnp.repeat(i, 2), POOL), None

    d, _ = jax.lax.scan(add, bp.start(POOL), jnp.arange(bp.SIZE))
    return bp.step(d, jnp.array([0, 0]), POOL)


def play(d, *choices):
    for pair in choices:
        d = STEP(d, jnp.array(pair))
    return d


def test_simultaneous_bans_mandatory_lead_and_selection_order():
    d = initial()
    assert (d.stage, d.t) == (bp.BAN, 0)
    assert MASK(d)[:, :12].all() and not MASK(d)[:, 12:].any()
    d = play(d, (1, 5), (2, 4))
    assert (d.stage, d.t) == (bp.BAN, 2)
    np.testing.assert_array_equal(np.where(~MASK(d)[0, :12])[0], [1, 2])
    np.testing.assert_array_equal(np.where(~MASK(d)[1, :12])[0], [4, 5])
    d = play(d, (0, 3))
    assert (d.stage, d.t) == (bp.LEAD, 0)
    np.testing.assert_array_equal(np.where(~MASK(d)[0, :12])[0], [3, 4, 5])
    np.testing.assert_array_equal(np.where(~MASK(d)[1, :12])[0], [0, 1, 2])
    d = play(d, (11, 10))
    assert (d.stage, d.t) == (bp.PICK, 0)
    assert MASK(d)[:, STOP].all() and not MASK(d)[0, 11] and not MASK(d)[1, 10]
    d = play(d, (8, 7), (2, 9), (7, 11), (1, 3), (9, 4))
    assert (d.stage, d.t) == (bp.BATTLE, 0)
    team, sizes = RESULT(d)
    np.testing.assert_array_equal(sizes, [6, 6])
    np.testing.assert_array_equal(team, [[11, 8, 2, 7, 1, 9], [22, 19, 21, 23, 15, 16]])


def test_stop_is_independent_and_early_finish_is_absorbing():
    d = play(initial(), (0, 1), (1, 2), (2, 3), (4, 5), (STOP, 9))
    assert (d.stage, d.t) == (bp.PICK, 1)
    np.testing.assert_array_equal(np.where(MASK(d)[0])[0], [STOP])
    np.testing.assert_array_equal(bp.invalid(MASK(d), jnp.array([0, 6])), [True, False])
    d = play(d, (0, 6), (STOP, STOP))
    assert d.stage == bp.BATTLE
    team, sizes = RESULT(d)
    np.testing.assert_array_equal(sizes, [1, 3])
    np.testing.assert_array_equal(team, [[4, 0, 0, 0, 0, 0], [17, 21, 18, 0, 0, 0]])
    again = play(d, (STOP, 2))
    for a, b in zip(d, again, strict=True):
        np.testing.assert_array_equal(a, b)
    empty = bp.empty(POOL)
    assert empty.stage == bp.BATTLE and (empty.squad == -1).all()
    assert not MASK(empty)[:, :12].any() and MASK(empty)[:, STOP].all()


def test_illegal_choices_fall_back_to_first_legal_per_seat():
    d = play(initial(), (0, 1))
    np.testing.assert_array_equal(bp.invalid(MASK(d), [-1, 13]), [True, True])
    np.testing.assert_array_equal(bp.invalid(MASK(d), [0, 0]), [True, False])
    d = play(d, (0, 0), (STOP, 99), (2, -1))
    np.testing.assert_array_equal(np.where(d.banned[0])[0], [0, 1, 2])
    np.testing.assert_array_equal(np.where(d.banned[1])[0], [0, 1, 2])
    assert (d.order[:, 3] == 0).all()


def test_view_exposes_bans_and_species_but_hides_foe_builds_picks_and_stop():
    # Each species has two privately configured builds.
    species = jnp.arange(48) % 24 + 1000
    a = initial()
    b = a._replace(squad=a.squad.at[1].add(24))
    bans = ((1, 7), (3, 8), (5, 4))
    a = play(a, *bans, (0, 2), (1, STOP))
    b = play(b, *bans, (0, 6), (1, 8))
    x, y = OBSERVE(a, species), OBSERVE(b, species)
    for field in ("squad", "ids", "banned", "order", "mask"):
        np.testing.assert_array_equal(getattr(x, field)[0], getattr(y, field)[0])
    np.testing.assert_array_equal(x.ids[0, 1], np.arange(1012, 1024))
    np.testing.assert_array_equal(x.ids[1], x.ids[0, ::-1])
    np.testing.assert_array_equal(x.banned[0], a.banned)
    np.testing.assert_array_equal(x.banned[1], a.banned[::-1])
    np.testing.assert_array_equal(x.order[0, :3], [0, 1, -1])
    assert not (x.order[1] == y.order[1]).all()


def test_short_squads_exhaustion_duplicate_slots_and_banned_kings():
    squads = jnp.array(
        [[0, 1, 2, 3, 3, 4, -1, -1, -1, -1, -1, -1], [1, 0, 2, 3, 4, 5, 6, -1, -1, -1, -1, -1]]
    )
    d = initial()._replace(squad=squads)
    view = OBSERVE(d, jnp.arange(7) + 1000)
    np.testing.assert_array_equal(view.ids[1, 1, 5:], [1004, -1, -1, -1, -1, -1, -1])
    np.testing.assert_array_equal(MASK(d)[:, :12].sum(-1), [7, 6])
    d = play(d, (1, 0), (0, 1), (2, 2), (3, 4), (4, 3), (5, 5))
    assert d.stage == bp.PICK
    np.testing.assert_array_equal(np.where(MASK(d)[0])[0], [STOP])
    np.testing.assert_array_equal(np.where(MASK(d)[1])[0], [6, STOP])
    d = play(d, (STOP, 6))
    assert d.stage == bp.BATTLE
    team, sizes = RESULT(d)
    np.testing.assert_array_equal(team, [[3, 3, 4, 0, 0, 0], [4, 3, 5, 6, 0, 0]])
    np.testing.assert_array_equal(sizes, [3, 4])
    kings = jnp.array([True, True, False, True, False, False, False])
    np.testing.assert_array_equal(jax.jit(bp.unpicked_kings)(d, kings), [2, 2])


def test_vmapped_scan_handles_different_finish_steps():
    @jax.jit
    @jax.vmap
    def resolve(actions):
        def advance(d, pair):
            return bp.step(d, pair, POOL), d.stage

        draft, stages = jax.lax.scan(advance, initial(), actions)
        return bp.result(draft)[1], stages

    actions = jnp.repeat(jnp.arange(bp.BANS + bp.TEAM)[None, :, None], 2, axis=2)
    sizes, stages = resolve(jnp.concatenate((actions, actions.at[:, 4:].set(STOP))))
    np.testing.assert_array_equal(sizes, [[6, 6], [1, 1]])
    np.testing.assert_array_equal(stages[0], [2, 2, 2, 3, 4, 4, 4, 4, 4])
    np.testing.assert_array_equal(stages[1], [2, 2, 2, 3, 4, 5, 5, 5, 5])
