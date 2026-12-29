"""OpenSeer 9417bbca potion reactions from fx_c2.cpp, fx_j1.cpp and fx_j3.cpp."""

import jax
import jax.numpy as jnp

from ..engine.context import foe
from ..engine.program import Phase as P
from ..engine.program import Source as S
from ..engine.state import active_rows
from .conditions import CLIENT_TO_ENGINE

SULI, ANCESTOR, TOH = 1597, 1954, 2127
POISON, BURN, SLEEP, DILI = (CLIENT_TO_ENGINE[i] for i in (1, 2, 8, 37))


def _male(c):
    return c.rules.genders[active_rows(c.s.team, c.s.active)] == 1


def _qiong_enabled(c):
    return ANCESTOR in c.rules.metadata["bindings"].values() or 2288 in c.rules.book.bindings


def _converted(c):
    # Cache only the bench reduction within this trace-local context. The
    # active soul's HP can change between two heals, even within one skill.
    if not hasattr(c, "qiong_bench"):
        bench = jnp.arange(c.rules.size) != c.s.active[:, None]
        living = c.s.present & (c.s.hp > 0) & ~c.s.vanished
        c.qiong_bench = (bench & living & (c.team_builds[:, :, 1] == ANCESTOR)).sum(-1)
    sources = c.qiong_bench + ((c.soul == ANCESTOR) & (c.hp > 0))
    # An explicit mark has its own healing counter and supersedes conversion.
    return jnp.where((c.status[:, POISON] > 0) & (c.get("qiong") == 0), foe(sources), 0)


def heal_in(c, mask, nominal, potion):
    """Handle H_HEAL_IN before applying any overflow cap or heal multiplier."""
    burn_block = c.off
    if 1829 in c.rules.metadata["bindings"].values():
        # Read current burn after 修 has performed its cure. The opposing
        # active soul acts after local marks and before its own bench/FX.
        burn_block = foe((c.soul == 1829) & (c.hp > 0)) & (c.status[:, BURN] > 0)
    guiling = c.off
    before_maze = before_qiong = ~c.off
    if "guiling" in c.rules.book.slots:
        guiling = c.get("guiling") > 0
        before_maze = ~guiling | (c.get("maze_before_guiling") > 0)
        before_qiong = ~guiling | (c.get("qiong_before_guiling") > 0)
    if potion:
        # Items resolve before H_APPEAR, including after voluntary switches.
        # TOH records the attempt even if no HP will be restored.
        c.set("toh_dose", ~c.off, jnp.where(foe(mask) & (c.soul == TOH), foe(nominal), 0))
        locked = c.get("potion_lock") > 0
        # Local effects fire in insertion order. A pre-existing mark can
        # charge HP before TOH's lock. Opposing hooks always run second.
        maze = (c.get("maze") > 0) & before_maze & (~locked | (c.get("maze_first") > 0))
        qiong = (c.get("qiong") > 0) & before_qiong & (~locked | (c.get("qiong_first") > 0))
        enemy = ~burn_block & ((c.get("potion_backlash") > 0) | (_converted(c) > 0))
        cost = mask & (maze | qiong | (~locked & ~guiling & enemy))
        c.hp = jnp.where(cost, jnp.maximum(1, c.hp - nominal), c.hp)
        mask &= ~locked & ~cost
    elif _qiong_enabled(c):
        # The first positive attempt counts even at full HP. Converted
        # poison and an explicitly applied mark have independent counters.
        mark = (c.get("qiong") > 0) & (c.get("qiong_healed") == 0)
        mark &= before_qiong
        poison = ~(burn_block | guiling) & (_converted(c) > 0) & (c.get("poison_healed") == 0)
        c.set("qiong_healed", mask & mark, 1)
        c.set("poison_healed", mask & poison, 1)
        c.afflict(foe(mask & (mark | poison)), POISON, turns=2)
    return mask & ~(burn_block | guiling)


def _lock(c, target):
    fresh = target & (c.get("potion_lock") == 0)
    c.set("maze_first", fresh, c.get("maze") > 0)
    c.set("qiong_first", fresh, c.get("qiong") > 0)
    c.grant("potion_lock", target, 5)


def apply_guiling(c, target, turns):
    """Refresh the existing team effect in place, preserving its insertion order."""
    fresh = target & (c.get("guiling") == 0)
    for mark in ("maze", "qiong"):
        c.set(mark + "_before_guiling", fresh, c.get(mark) > 0)
    c.grant("guiling", target, turns)


def _mark(c, target):
    c.grant("qiong", target, 3)
    c.set("qiong_healed", target, 0)


def _true_damage(c, target, amount):
    loss = c.hurt(target, amount, true=True)
    recover = (loss > 0) & (c.hp > 0) & (c.status[:, DILI] > 0)
    c.hp = jnp.where(recover, jnp.minimum(c.cap, c.hp + amount * 8 // 10), c.hp)


def register(book):
    if not book.openseer_extras:
        return

    # TF_FOE binds to the receiving fighter and is dispellable. TF_SIDE
    # survives switches. Named marks have their own non-dispellable clocks.
    book.fields("potion_backlash", timed=True, public=True)
    book.fields("potion_lock", team=True, public=True)
    book.fields("maze", "maze_end", "qiong", public=True)
    book.fields("maze_first", "qiong_first", "maze_start", "suli_hit", "toh_dose")
    book.fields("maze_before_guiling", "qiong_before_guiling")
    book.fields("qiong_snapshot", "qiong_healed", "poison_healed")

    @book.on(P.HIT, S.EFFECT, 69)
    def backlash(c):
        c.set("potion_backlash", foe(c.hit & c.effect(69)), foe(c.arg(69)) + 1)

    @book.on(P.SELECT, S.SOUL, TOH)
    def toh(c, match):
        _lock(c, foe(match & (c.get("age") == 0)))

    @book.on(P.SELECT, S.SOUL, ANCESTOR)
    def snapshot(c, _):
        # The round snapshot includes the potion, before appearance effects.
        c.set("qiong_snapshot", ~c.off, c.hp)

    @book.on(P.SELECT, S.SOUL, SULI)
    def appear(c, match):
        c.set("maze", foe(match & (c.get("age") == 0)) & _male(c), 1)

    @book.on(P.START, S.SOUL, SULI)
    def start(c, match):
        maze = foe(c.get("maze") > 0)
        c.set("maze_start", match, maze)
        c.change(match & maze, [0, 1, 0, 1, 0, 1])
        c.change(foe(match & ~maze), [0, -1, 0, -1, 0, -1])

    @book.on(P.MASK)
    def maze_lock(c):
        c.can_swap &= c.get("maze_end") == 0

    @book.on(P.PHASE)
    def qiong_damage(c):
        if _qiong_enabled(c):
            count = (c.get("qiong") > 0) + _converted(c)
            _true_damage(c, foe(c.acting) & (count > 0), (c.cap // 6) * count)

    @book.on(P.BEFORE_USE, S.EFFECT, 1805)
    def bonus(c):
        # H_POWER tests the target before this hit wakes it up or applies sleep.
        c.amp += 100 * (c.effect(1805) & ~foe((c.status > 0).any(-1)) & ~c.muted)

    @book.on(P.SKILL_EFFECT, S.SOUL, SULI)
    def sleep(c, match):
        first = match & (c.hit | c.strike) & (c.get("suli_hit") == 0)
        c.set("suli_hit", first, 1)
        landed = c.afflict(first, SLEEP)
        c.clear_turns(foe(first & ~landed))

    @book.on(P.SKILL_EFFECT, S.EFFECT, 2288)
    def miss(c):
        # Both moves with 2288 are sure hits. Blindness on a sure hit
        # suppresses effects without triggering the invalidation branch.
        invalid = c.used & (c.blocked | (~c.sure & ~c.hit))
        _mark(c, foe(invalid & c.effect(2288)))

    @book.on(P.POWER, S.EFFECT, 1806)
    def weave(c):
        hit = c.hit & c.effect(1806) & ~c.muted
        male = foe(_male(c))
        c.heal(hit & ~male, c.cap, skill=True)
        c.skip_cost |= hit & male & foe(c.get("maze") > 0)
        c.set("maze", foe(hit & male), 1)

    @book.on(P.POWER)
    def damage(c):
        maze = c.get("maze_start") > 0
        c.amp += 30 * ((c.soul == SULI) & ~maze)
        c.cut += 30 * ((c.soul == SULI) & maze)

    @book.on(P.BATTLE_END, S.SOUL, ANCESTOR, TOH)
    def end_battle(c, match):
        # A faster KO can prevent the opposing soul from responding.
        for side in (c.execute_first, 1 - c.execute_first):
            live = match & (jnp.arange(2) == side) & (c.hp > 0)
            returned = live & (c.soul == TOH) & (c.get("age") == 1)
            _true_damage(c, foe(returned), 2 * foe(c.get("toh_dose")))
            user = live & (c.soul == ANCESTOR)
            gained = c.hp > c.get("qiong_snapshot")
            c.change(user & gained, [1, 3, 1, 3, 1, 1])
            _mark(c, foe(user & gained & (2 * c.hp > c.cap)))
            low = 2 * c.hp < c.cap
            healed = c.heal(user & ~gained, (c.cap // 3) * (1 + low))
            c.deal(low & (healed > 0), healed, percent=True)

    @book.on(P.TICK)
    def expire(c):
        c.set("potion_lock", ~c.off, jnp.maximum(0, c.get("potion_lock") - 1))
        # Keep the new clock independent of the crossed-seat scatter in
        # BATTLE_END. Unoptimized CUDA fusion can otherwise read the old mark.
        clock = jnp.maximum(0, c.get("qiong") - 1)
        c.effects["qiong"] = jax.lax.optimization_barrier(clock) if _qiong_enabled(c) else clock
        c.set("qiong_first", c.get("qiong") == 0, 0)
        # X_MAZEEND begins after fx_tick and lasts through the next turn.
        ends = (c.get("maze") > 0) & (c.hp > 0) & (c.stage == 0).all()
        c.set("maze_end", ~c.off, ends)
        c.set("maze", ends, 0)
        c.set("maze_first", ends, 0)
        if "guiling" in book.slots:
            c.set("maze_before_guiling", ends, 0)
            c.set("qiong_before_guiling", c.get("qiong") == 0, 0)
        for name in ("qiong_healed", "poison_healed", "toh_dose"):
            c.set(name, ~c.off, 0)

    @book.on(P.JUDGE, S.SOUL, TOH)
    def refresh(c, match):
        # H_DEFEATED / H_KILL happen after fx_tick, so five full turns remain.
        _lock(c, foe(match & (c.hp <= 0).any()))

    @book.on(P.JUDGE, S.SOUL, ANCESTOR)
    def not_kill(c, match):
        active = match & c.used & c.attack & (c.hp > 0).all()
        lost = foe(c.hp < c.get("qiong_snapshot"))
        c.grant("crit", active & lost, 2)
        c.grant("skill_lock", foe(active & ~lost), 1)
