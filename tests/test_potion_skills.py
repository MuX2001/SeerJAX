"""OpenSeer companion move effects in a small CUDA battle."""

import jax
import jax.numpy as jnp
import pytest

from seerjax import battle, rules
from seerjax.engine import Build, FixedTeams, Resistance, Source, compile_scenario
from seerjax.mechanics import potion_skills

STEP = jax.jit(battle.step)


@pytest.fixture(scope="module")
def initial():
    def basics(book):
        book.supported[Source.SUIT].add(0)
        book.fields("lock_up", "lock_down", timed=True)
        book.fields("blocked_status_once")

    def fighter(index, speed):
        stats = (900, 150, 800, 150, 800, speed)
        skills = tuple(range(5 * index + 1, 5 * index + 6))
        return Build(index + 1, None, 0, None, Resistance(0, 0), 1, stats, skills)

    def move(mid, *effects, power=None):
        return {
            "id": mid,
            "type": 1,
            "category": 4 if power is None else 1,
            "power": power or 0,
            "priority": 0,
            "max_pp": 5,
            "accuracy": 100,
            "must_hit": True,
            "effects": effects,
        }

    moves = [
        move(1, (433, [3, 0, 2, 2, 2, 1, 1]), (707, [4, 2, 2])),
        move(2, (1067, [4, 2, 2, 3]), (1923, [1])),
        move(3, (1416, [2, 2, 100]), power=0),
        move(4, (2350, [30]), power=1),
        move(5, (1159, [1]), (761, [1, 100])),
        move(6, (1156, []), power=100),
        move(7, (1268, [3]), power=100),
        move(8, (444, [])),
        move(9, (1072, [30, 15, 60])),
        move(10, (976, [1])),
        move(11),
        move(12, power=100),
        move(13, (761, [1, 100])),
        move(14, (1922, [1])),
        move(15, (1660, [100, 28, 2])),
    ]
    scenario = compile_scenario(
        pool=FixedTeams(jnp.array([[0, 1], [2, 1]], jnp.int32)),
        builds=[fighter(0, 150), fighter(1, 130), fighter(2, 100)],
        moves=moves,
        elements=[1],
        relations=jnp.ones((1, 1, 2)),
        registrations=[basics, potion_skills.register],
        engine=rules.OPENSEER,
        pots=1,
    )
    assert not scenario.metadata["unsupported"]
    return battle.reset(17, 2, rules=scenario)


def play(state, a, b):
    result = STEP(state, jnp.array([a, b], dtype=jnp.int32))
    assert not result.invalid
    return result.state


def test_turns_start_on_cast_and_follow_skill_uses(initial):
    weak = initial._replace(hp=initial.hp.at[0, 0].set(150))
    first = play(weak, 0, 0)
    assert first.hp[0, 0] == 900
    assert first.stages[0].tolist() == [0, 2, 2, 2, 1, 1]
    item = play(first, 17, 0)
    assert item.stages[0].tolist() == first.stages[0].tolist()
    last = play(item, 4, 0)
    assert last.stages[0].tolist() == [0, 4, 4, 4, 2, 2]
    assert last.effect("stage_turns")[0] == 0


def test_safety_mode_blocks_and_drains_only_below_half(initial):
    low = initial._replace(hp=initial.hp.at[0, 0].set(449))
    assert play(low, 1, 1).hp[:, 0].tolist() == [749, 600]
    half = initial._replace(hp=initial.hp.at[0, 0].set(450))
    assert play(half, 1, 1).hp[:, 0].tolist() == [900, 900]


def test_healing_denial_after_slower_move_blocks_next_potion(initial):
    weak = initial._replace(hp=initial.hp.at[0, 0].set(300))
    first = play(weak, 4, 2)
    assert first.effect("stop_healing").tolist() == [1, 0]
    used = play(first, 16, 0)
    assert used.hp[0, 0] == 300
    assert play(used, 16, 0).hp[0, 0] == 550


def test_sacrifice_transfers_evasion_to_replacement(initial):
    fallen = play(initial, 2, 0)
    assert fallen.pending.tolist() == [True, False]
    assert fallen.hp[:, 0].tolist() == [0, 450]
    revived = play(fallen, 6, 11)
    assert revived.effect("dodge").tolist() == [2, 0]
    assert not revived.effect("next_evasion").any()


def test_floor_and_recovery_depend_on_opposing_debuffs(initial):
    weak = initial._replace(hp=initial.hp.at[0, 0].set(300))
    assert play(weak, 3, 0).hp[:, 0].tolist() == [660, 540]
    debuff = weak._replace(stages=weak.stages.at[1, 0].set(-1))
    assert play(debuff, 3, 0).hp[:, 0].tolist() == [300, 720]


def test_kill_rewards_after_pp_cost_and_delayed_status(initial):
    reserve = play(initial, 6, 0)
    weak = reserve._replace(hp=reserve.hp.at[0, 1].set(300).at[1, 0].set(1))
    refill = play(weak, 0, 0)
    assert refill.hp[0, 1] == 900 and refill.pp[0, 1, 0] == 5
    defeated = play(weak, 1, 0)
    assert defeated.effect("next_dots").tolist() == [3, 0]
    incoming = play(defeated, 11, 6)
    assert not incoming.status.any()
    affected = play(incoming, 17, 17)
    assert (affected.status[1, 1:4] > 0).all()
    assert not affected.effect("next_dots").any()


def test_stolen_boost_grants_immunity_and_triggers_fallback_pp_loss(initial):
    raised = initial._replace(stages=initial.stages.at[1, 1].set(2))
    cast = play(raised, 4, 4)
    assert cast.stages[:, 1].tolist() == [2, 0]
    assert not cast.status.any() and not cast.effect("charges").any()
    assert cast.pp[0, 0].tolist() == [3, 3, 3, 3, 2]


def test_slow_dispel_silences_the_next_attribute_skill(initial):
    first = play(initial, 0, 3)
    assert not first.effect("stage_turns").any()
    assert first.effect("disable_attribute").tolist() == [1, 0]
    denied = play(first, 0, 0)
    assert denied.stages.tolist() == first.stages.tolist()
    assert not denied.effect("disable_attribute").any()


def test_consecutive_uses_and_pp_transfer(initial):
    reserve = play(initial, 6, 0)
    first = play(reserve, 3, 0)
    second = play(first, 3, 0)
    assert first.hp[1, 0] == 630 and second.hp[1, 0] == 225
    transferred = play(second, 2, 0)
    assert transferred.pp[0, 1].tolist() == [5, 5, 4, 4, 5]
    assert transferred.pp[1, 0].tolist() == [0, 4, 4, 4, 4]
    assert not transferred.effect("repeat_1072").any()
