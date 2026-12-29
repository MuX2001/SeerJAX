"""CUDA checks of OpenSeer 9417bbca item -> appearance -> phase -> KO ordering."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from seerjax import battle, rules
from seerjax.engine import Build, FixedTeams, Phase, Resistance, Source, compile_scenario, potions
from seerjax.engine import battle as engine
from seerjax.engine.context import Context
from seerjax.mechanics import open_status, potion_souls
from seerjax.mechanics.souls import register_tianfeng

NORMAL, ANCESTOR, TOH, SULI, FEMALE, ROYAL, SWORD, TIANFENG = range(8)
IDLE, KILL, CURSE, HEAL, WEAVE = range(5)
SWAP, PASS, XIU, LEI, LONG, HP, PP = 6, 11, 12, 13, 14, 16, 17
STEP = jax.jit(battle.step)
START = jax.jit(engine.start)


@pytest.fixture(scope="module")
def scenario():
    def setup(book):
        book.supported[Source.SUIT].add(0)
        book.supported[Source.SOUL].update((1723, 1829))
        book.fields("royal_suppress", "guiling", "drain_no_heal", team=True)

        @book.on(Phase.HIT, Source.MOVE, 4)
        def restore(c, match):
            c.heal(match & c.hit, 120, skill=True)

    souls = (None, 1954, 2127, 1597, None, 1723, 1829, 2090)
    fighters = [
        Build(
            i + 1,
            soul,
            0,
            None,
            Resistance(0, 0),
            1,
            (1000, 500, 200, 500, 200, 100 + i),
            (1, 2, 3, 4, 5),
            gender=2 if i == FEMALE else 1,
        )
        for i, soul in enumerate(souls)
    ]
    moves = [
        {
            "id": i + 1,
            "type": 1,
            "category": 1 if i == KILL else 4,
            "power": 3000 if i == KILL else 0,
            "priority": 3 if i == IDLE else 0,
            "max_pp": 10,
            "accuracy": 100,
            "must_hit": True,
            "effects": effects,
        }
        for i, effects in enumerate(([], [], [(69, [5])], [], [(1806, [])]))
    ]
    return compile_scenario(
        pool=FixedTeams(jnp.array([[0, 1], [1, 0]], jnp.int32)),
        builds=fighters,
        moves=moves,
        elements=[1],
        relations=jnp.ones((1, 1, 2)),
        registrations=[setup, potion_souls.register, register_tianfeng],
        engine=rules.OPENSEER,
        item_count=5,
        pots=1,
    )


def begin(scenario, own=NORMAL, other=NORMAL, *, bench=FEMALE, hp=1000, enemy_hp=1000):
    s = START(jnp.uint32(7), scenario, jnp.array([[own, bench], [other, NORMAL]]))
    return s._replace(hp=s.hp.at[0, 0].set(hp).at[1, 0].set(enemy_hp))


def play(s, a, b):
    tr = STEP(s, jnp.array([a, b]))
    assert not tr.invalid
    return tr.state


def test_toh_heals_before_appearance_then_punishes_the_nominal_dose(scenario):
    s = begin(scenario, TOH, enemy_hp=900)
    s = play(s, IDLE, HP)
    assert s.hp[1, 0] == 500  # only 100 HP fit, but the retaliation still deals 2 × 250
    assert s.effect("potion_lock")[1] == 4
    s = play(s, IDLE, LEI)
    assert s.hp[1, 0] == 500 and s.potions[1, 1] == 4
    s = play(s, IDLE, HEAL)
    assert s.hp[1, 0] == 620
    s = play(s, SWAP, SWAP)
    assert s.effect("potion_lock")[1] == 1
    s = s._replace(hp=s.hp.at[1, 1].set(200))
    s = play(s, IDLE, HP)
    assert s.hp[1, 1] == 200 and s.effect("potion_lock")[1] == 0
    assert play(s, IDLE, HP).hp[1, 1] == 450


def test_toh_switch_and_reentry_charge_even_when_already_locked(scenario):
    s = begin(scenario, bench=TOH, enemy_hp=600)
    s = play(s, SWAP, XIU)
    assert s.hp[1, 0] == 430
    s = play(s, 5, PP)
    s = play(s, SWAP, XIU)
    assert s.hp[1, 0] == 90 and s.effect("potion_lock")[1] == 4
    s = begin(scenario, TOH, enemy_hp=300)
    assert play(s, IDLE, LONG).hp[1, 0] == 300


@pytest.mark.parametrize("fallen", [0, 1])
def test_toh_five_turn_refresh_on_either_ko_survives_forced_switch(scenario, fallen):
    s = begin(scenario, TOH)
    s = play(s, PP, KILL) if fallen == 0 else play(s, KILL, PP)
    assert s.pending[fallen] and s.effect("potion_lock")[1] == 5
    s = play(s, SWAP, PASS) if fallen == 0 else play(s, PASS, SWAP)
    assert s.effect("potion_lock")[1] == 5


def test_effect_69_leaves_one_hp_and_follows_target_only(scenario):
    s = begin(scenario, enemy_hp=350)
    s = play(s, CURSE, HP)
    assert s.hp[1, 0] == 600 and s.effect("potion_backlash")[1] == 5
    s = play(s, SWAP, LEI)
    assert s.hp[1, 0] == 270
    s = play(s, IDLE, LEI)
    assert s.hp[1, 0] == 1
    s = play(s, IDLE, SWAP)
    assert s.effect("potion_backlash")[1] == 0


def test_ancestor_bench_poison_substitution_and_xiu_cure(scenario):
    s = begin(scenario, bench=ANCESTOR)
    s = s._replace(status=s.status.at[1, 1].set(4))
    converted = play(s, IDLE, HP)
    assert converted.hp[1, 0] == 1000 - 250 - 1000 // 6
    cured = play(converted, IDLE, XIU)
    assert cured.hp[1, 0] == converted.hp[1, 0] + 170
    assert not cured.status[1].any()
    dead = s._replace(hp=s.hp.at[0, 1].set(0))
    assert play(dead, IDLE, HP).hp[1, 0] == 1000 - 1000 // 8


def test_ancestor_snapshot_excludes_potion_and_tracks_actual_heal(scenario):
    s = begin(scenario, ANCESTOR, hp=100)
    s = play(s, HP, IDLE)
    assert s.hp[0, 0] == 1000 and s.hp[1, 0] == 350
    assert not s.stages.any() and not s.effect("qiong").any()
    s = begin(scenario, ANCESTOR, hp=600)
    s = play(s, HEAL, IDLE)
    np.testing.assert_array_equal(s.stages[0], [1, 3, 1, 3, 1, 1])
    assert s.effect("qiong")[1] == 2
    hit = play(s, SWAP, HP)
    assert hit.hp[1, 0] == 1000 - 250 - 1000 // 6
    assert hit.effect("qiong")[1] == 1
    healed = play(hit, IDLE, HEAL)
    assert healed.status[1, 1] == 1 and healed.effect("qiong")[1] == 0
    assert play(s, IDLE, SWAP).effect("qiong")[1] == 0


def test_suli_item_precedes_maze_and_expiry_restricts_only_one_turn(scenario):
    s = begin(scenario, SULI, enemy_hp=500)
    s = play(s, PP, HP)
    assert s.hp[1, 0] == 750 and s.effect("maze")[1] == 1
    np.testing.assert_array_equal(s.stages[0], [0, 1, 0, 1, 0, 1])
    s = play(s, SWAP, HP)
    assert s.hp[1, 0] == 500 and s.effect("maze")[1] == 0
    assert s.effect("maze_end")[1] == 1 and not battle.legal_mask(s)[1, SWAP]
    raw = jnp.array([101, 101])
    amp = jnp.array([20, 20])
    # The target's 120% vulnerability rounds before the attacker's +20%.
    actual = open_status.attack_damage(raw, amp, s.status, Context(s))
    np.testing.assert_array_equal(actual, [101 * 220 // 100 * 120 // 100, 121])
    s = play(s, IDLE, IDLE)
    assert s.last[1, 1] == 0 and battle.legal_mask(s)[1, SWAP]


def test_suli_gender_first_hit_and_1806(scenario):
    s = begin(scenario, SULI, FEMALE, hp=200)
    s = play(s, WEAVE, PP)
    assert not s.effect("maze").any() and s.hp[0, 0] == 1000
    assert s.status[1, 8] > 0 and s.pp[0, 0, WEAVE] == 9
    np.testing.assert_array_equal(s.stages[1], [0, -1, 0, -1, 0, -1])
    s = play(s, IDLE, XIU)
    assert s.status[1, 8] == 0
    male = play(begin(scenario, SULI), WEAVE, PP)
    assert male.pp[0, 0, WEAVE] == 10 and male.effect("maze")[1] == 1


def test_heal_reductions_use_current_soul_and_status_before_round_start(scenario):
    s = begin(scenario, ROYAL, enemy_hp=100)
    s = play(s, IDLE, HP)
    assert s.hp[1, 0] == 225
    s = play(s, IDLE, HP)
    assert s.hp[1, 0] == 350
    assert play(s, SWAP, HP).hp[1, 0] == 600
    s = begin(scenario, SWORD, enemy_hp=300)
    s = s._replace(status=s.status.at[1, 3].set(3))
    assert play(s, IDLE, HP).hp[1, 0] == 300 - 1000 // 8
    assert play(s, IDLE, XIU).hp[1, 0] == 470


def test_tianfeng_fourth_entry_only_reduces_healing_after_appearance(scenario):
    s = begin(scenario, TIANFENG, enemy_hp=100)
    for i in range(3):
        s = play(s, SWAP, IDLE)
        s = play(s, 5, HP if i == 2 else IDLE)
    assert s.effect("entries")[0] == 4 and s.effect("entry_buff")[0] == 1
    assert s.hp[1, 0] == 350
    s = play(s, IDLE, HP)
    assert s.hp[1, 0] == 475 and s.effect("entry_buff")[0] == 0
    assert play(s, IDLE, HP).hp[1, 0] == 725


def test_guiling_blocks_enemy_potion_backlash(scenario):
    s = play(begin(scenario, enemy_hp=500), CURSE, PP)
    s = s._replace(effects=s.effects.at[1, scenario.book.slots["guiling"]].set(2))
    s = play(s, IDLE, HP)
    assert s.hp[1, 0] == 500 and s.potions[1, 4] == 98


@pytest.mark.parametrize("mark", ["maze", "qiong"])
def test_guiling_and_earlier_local_marks_keep_insertion_order(scenario, mark):
    @jax.jit
    def attempt(s, early):
        c = Context(s)
        c.set(mark, ~c.off, early)
        potion_souls.apply_guiling(c, ~c.off, 3)
        c.set(mark, ~c.off, 1)
        # Extending an existing lock cannot change the order of its callbacks.
        potion_souls.apply_guiling(c, ~c.off, 4)
        potions.apply(c, jnp.array([HP, HP]))
        return c.finish()

    s = attempt(begin(scenario), jnp.array([1, 0]))
    assert s.hp[:, 0].tolist() == [750, 1000]
    assert s.potions[:, 4].tolist() == [98, 98]
