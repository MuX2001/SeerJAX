"""CUDA item regressions for OpenSeer 9417bbca, core.cpp and capi.cpp."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from seerjax import battle, rules
from seerjax.engine import Build, FixedTeams, Resistance, Source, compile_scenario

# External action IDs, independent of the implementation under test.
SWAP, PASS, XIU, LEI, LONG, FLEE, HP, PP = 6, 11, 12, 13, 14, 15, 16, 17
STEP = jax.jit(battle.step)
VIEW = jax.jit(battle.observe)
MASK = jax.jit(battle.legal_mask)


def _scenario(engine, *, item_count=5, pots=1):
    def register(book):
        book.supported[Source.SUIT].add(0)
        book.fields("lock_down", timed=True)

    def fighter(index):
        stats = (700, 100, 100, 100, 100, 100 + index)
        return Build(index, None, 0, None, Resistance(0, 0), 1, stats, (1, 2, 3, 4, 5))

    moves = [
        {
            "id": i,
            "type": 1,
            "category": 4,
            "power": 0,
            "priority": 0,
            "max_pp": pp,
            "accuracy": 100,
            "must_hit": True,
            "effects": [],
        }
        for i, pp in enumerate((35, 8, 12, 4, 5), 1)
    ]
    return compile_scenario(
        pool=FixedTeams(jnp.array([[0, 1], [1, 0]], jnp.int32)),
        builds=[fighter(1), fighter(2)],
        moves=moves,
        elements=[1],
        relations=jnp.ones((1, 1, 2)),
        registrations=[register],
        engine=engine,
        item_count=item_count,
        pots=pots,
    )


@pytest.fixture(scope="module", params=(rules.OPENSEER_CORE, rules.OPENSEER))
def initial(request):
    return battle.reset(1, 2, rules=_scenario(request.param))


def play(state, a, b):
    tr = STEP(state, jnp.array([a, b]))
    assert not tr.invalid
    return tr.state


def test_fixed_stock_mask_and_waste_thresholds(initial):
    s = initial
    np.testing.assert_array_equal(s.potions[0], [5, 5, 5, 0, 99, 99, 250, 20, 0, 0, 0])
    assert MASK(s).shape == (2, 18)
    np.testing.assert_array_equal(np.flatnonzero(MASK(s)[0]), [0, 1, 2, 3, 4, SWAP, HP, PP])
    # At exactly 250 missing HP the plain bottle ties Lei. At 251 Lei wins.
    wounded = s._replace(hp=s.hp.at[:, 0].set(jnp.array([450, 449])))
    np.testing.assert_array_equal(MASK(wounded)[:, XIU:FLEE], [[0, 0, 0], [0, 1, 0]])
    # Status resistance alone never warrants Xiu, but poison does.
    affected = s._replace(status=s.status.at[0, 39].set(2).at[1, 1].set(2))
    np.testing.assert_array_equal(MASK(affected)[:, XIU], [False, True])
    # Long is useful on missing PP only when the ordinary PP dose is unavailable.
    low = s._replace(pp=s.pp.at[:, 0, 0].set(0), potions=s.potions.at[1, 5].set(0))
    np.testing.assert_array_equal(MASK(low)[:, LONG], [False, True])
    assert MASK(low._replace(stages=s.stages.at[0, 3].set(-1)))[0, LONG]


def test_specials_clear_before_healing_and_respect_stage_lock(initial):
    s = initial._replace(
        hp=initial.hp.at[:, 0].set(100),
        status=initial.status.at[0, jnp.array([1, 8, 37])].set(2),
    )
    used = play(s, XIU, LEI)
    # Xiu clears both poison and the healing bonus before recovering 170.
    np.testing.assert_array_equal(used.hp[:, 0], [270, 430])
    assert not used.status.any()
    np.testing.assert_array_equal(used.potions[:, :3], [[4, 5, 5], [5, 4, 5]])
    np.testing.assert_array_equal(used.potions[:, 8:], [[0, 0, 1], [0, 0, 1]])

    stages = jnp.array([2, -3, 0, 1, -1, 3])
    weak = initial._replace(
        stages=jnp.stack((stages, stages)),
        pp=initial.pp.at[:, 0].set(1),
        effects=initial.effects.at[1, initial.scenario.book.slots["lock_down"]].set(2),
    )
    boosted = play(weak, LONG, LONG)
    np.testing.assert_array_equal(boosted.stages[0], [2, 0, 0, 1, 0, 3])
    np.testing.assert_array_equal(boosted.stages[1], stages)
    np.testing.assert_array_equal(boosted.pp[:, 0], [[6, 6, 6, 4, 5]] * 2)


def test_plain_bottles_are_team_stock_and_expose_only_nominal_hp(initial):
    s = initial._replace(
        hp=initial.hp.at[0, 0].set(675),
        pp=initial.pp.at[1, 0].set(0),
        potions=initial.potions.at[0, 4].set(1).at[1, 5].set(1),
    )
    used = play(s, HP, PP)
    assert used.hp[0, 0] == 700
    np.testing.assert_array_equal(used.pp[1, 0], [20, 8, 12, 4, 5])
    np.testing.assert_array_equal(used.pp[:, 1], s.pp[:, 1])
    np.testing.assert_array_equal(used.potions[:, 8:], [[250, 1, 1], [0, 0, 1]])
    np.testing.assert_array_equal(MASK(used)[:, HP:], [[0, 1], [1, 0]])
    np.testing.assert_allclose(
        VIEW(used).features[:, -14:],
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 250 / 300, 0, 0, 250 / 300, 0.1],
        ],
    )
    swapped = play(used, SWAP, 0)
    np.testing.assert_array_equal(swapped.potions[:, :10], used.potions[:, :10])
    assert not swapped.potions[:, 10].any() and not MASK(swapped)[0, HP]
    fresh = jax.jit(battle.restart)(swapped, jnp.uint32(1))
    np.testing.assert_array_equal(fresh.potions, initial.potions)


def test_opponent_cannot_observe_unexposed_plain_bottles(initial):
    private = initial.potions.at[1, 4:8].set(jnp.array([3, 0, 150, 10]))
    altered = initial._replace(potions=private)
    left, right = VIEW(initial), VIEW(altered)
    np.testing.assert_array_equal(left.features[0], right.features[0])
    np.testing.assert_array_equal(left.mask[0], right.mask[0])
    np.testing.assert_allclose(right.features[1, -6:], [1, 0.5, 0, 0, 0, 0])
    # Public signals include special counts, previous item use and capped HP history.
    shown = private.at[1, 1].set(2).at[1, 8:].set(jnp.array([150, 12, 1]))
    public = VIEW(initial._replace(potions=shown)).features[0, -14:]
    np.testing.assert_allclose(public[4:8], [1, 0.4, 1, 1])
    np.testing.assert_allclose(public[-2:], [0.5, 1])


def test_nonstandard_doses_use_each_players_own_bag(initial):
    bag = initial.potions.at[0, 6].set(150).at[1, 7].set(10)
    s = initial._replace(
        potions=bag,
        hp=initial.hp.at[0, 0].set(100),
        pp=initial.pp.at[1, 0].set(0),
    )
    assert MASK(s)[0, XIU]  # Xiu's 170 HP beats this side's 150 HP.
    used = play(s, HP, PP)
    assert used.hp[0, 0] == 250
    np.testing.assert_array_equal(used.pp[1, 0], [10, 8, 10, 4, 5])
    np.testing.assert_allclose(VIEW(used).features[:, -2:], [[0, 0], [0.5, 0.1]])


def test_visible_hp_dose_survives_healing_modifiers(initial):
    # Truncate the 99% removed by heal_less, not the remaining one percent.
    s = initial._replace(
        hp=initial.hp.at[:, 0].set(100),
        effects=initial.effects.at[0, initial.scenario.book.slots["heal_block"]].set(2),
        status=initial.status.at[1, 37].set(2),
    )
    after = play(s, HP, HP)
    np.testing.assert_array_equal(after.hp[:, 0], [103, 425])
    np.testing.assert_array_equal(after.potions[:, 8], [250, 250])
    np.testing.assert_allclose(VIEW(after).features[:, -2], [250 / 300] * 2)


def test_manual_waste_allowed_only_while_stocked_and_fighting(initial):
    s = initial._replace(potions=initial.potions.at[0, 2].set(1))
    assert not MASK(s)[0, LONG]
    used = play(s, LONG, 0)
    assert used.potions[0, 2] == 0
    forced = used._replace(hp=used.hp.at[0, 0].set(0), pending=jnp.array([True, False]))
    np.testing.assert_array_equal(np.flatnonzero(MASK(forced)[0]), [SWAP])
    np.testing.assert_array_equal(np.flatnonzero(MASK(forced)[1]), [PASS])
    for current, actions in (
        (used, [LONG, HP]),
        (used, [HP, FLEE]),
        (used._replace(done=jnp.bool_(True)), [XIU, LEI]),
        (forced, [XIU, PASS]),
        (forced, [SWAP, LEI]),
    ):
        tr = STEP(current, jnp.array(actions))
        assert tr.invalid
        for a, b in zip(jax.tree.leaves(tr.state), jax.tree.leaves(current), strict=True):
            np.testing.assert_array_equal(a, b)
    replaced = play(forced, SWAP, PASS)
    np.testing.assert_array_equal(replaced.potions, forced.potions)
    assert replaced.round == forced.round
    exhausted = initial._replace(pp=jnp.zeros_like(initial.pp))
    waited = play(exhausted, PASS, PASS)
    np.testing.assert_array_equal(waited.potions, initial.potions)


@pytest.mark.parametrize("count,mode,choices", [(3, 0, [XIU, LEI, LONG]), (0, 2, [])])
def test_no_plain_or_no_items_does_not_draw(count, mode, choices):
    scenario = _scenario(rules.OPENSEER, item_count=count, pots=mode)
    s = battle.reset(2, 2, rules=scenario)
    np.testing.assert_array_equal(s.rng, rules.open_seed(2))
    np.testing.assert_array_equal(s.potions[0, :6], [count, count, count, 0, 0, 0])
    np.testing.assert_array_equal(np.flatnonzero(MASK(s)[0, XIU:]) + XIU, choices)


def test_random_stocks_follow_the_two_seat_splitmix_stream():
    scenario = _scenario(rules.OPENSEER, pots=2)
    seeds = jnp.array([0, 18, 29, 32, 289], jnp.uint32)
    states = jax.jit(jax.vmap(lambda seed: battle.reset(seed, 2, rules=scenario)))(seeds)
    # R and Q rolls are per seat. R ending in 8 consumes an extra stock roll
    # before the next seat is initialized. Seed 32 exercises this on both sides.
    np.testing.assert_array_equal(
        states.potions[:, :, 4:8],
        [
            [[99, 99, 250, 20], [4, 99, 250, 20]],
            [[99, 0, 250, 20], [0, 99, 250, 5]],
            [[99, 99, 150, 20], [4, 99, 250, 5]],
            [[4, 99, 250, 20], [5, 99, 250, 20]],
            [[2, 99, 300, 20], [99, 99, 200, 20]],
        ],
    )

    # Extra rolls from either seat must also advance the subsequent battle stream.
    @jax.jit
    @jax.vmap
    def expected_cursor(seed, count):
        return jax.lax.fori_loop(
            0, count, lambda _, rng: rules.open_draw(rng)[0], rules.open_seed(seed)
        )

    np.testing.assert_array_equal(states.rng, expected_cursor(seeds, jnp.array([5, 4, 5, 6, 5])))
