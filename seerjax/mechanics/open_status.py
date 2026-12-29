"""Action and end-of-turn status gates for the optional OpenSeer 9417bbca rules."""

import jax.numpy as jnp

from ..engine.context import choose, foe
from ..engine.open_math import cut
from .conditions import CLIENT_TO_ENGINE

# OpenSeer and the client use the same indices for these effects. Keep the
# actual state indexed by SeerJAX's condition IDs throughout.
POISON = CLIENT_TO_ENGINE[1]
BURN = CLIENT_TO_ENGINE[2]
PARASITE = CLIENT_TO_ENGINE[4]
FROSTBITE = CLIENT_TO_ENGINE[5]
CONFUSE = CLIENT_TO_ENGINE[10]
FLAMMABLE = CLIENT_TO_ENGINE[13]
BLEED = CLIENT_TO_ENGINE[16]
BLIND = CLIENT_TO_ENGINE[20]
DAZE = CLIENT_TO_ENGINE[29]
SILENCE = CLIENT_TO_ENGINE[30]
SUBMIT = CLIENT_TO_ENGINE[31]
OVERCLOCK = CLIENT_TO_ENGINE[35]
BIND = CLIENT_TO_ENGINE[28]
PALSY = CLIENT_TO_ENGINE[19]


def priority(c):
    # The bind clamp is applied after skill and soul bonuses.
    value = c.priority + (c.status[:, OVERCLOCK] > 0)
    disabled = c.status[:, BIND] > 0
    if "maze_end" in c.rules.book.slots:
        disabled |= c.get("maze_end") > 0
    return jnp.where(disabled, jnp.minimum(0, value), value)


def refill(c):
    """Overclock restores just the selected slot even when control prevents use."""
    mask = c.acting & c.selected & (c.status[:, OVERCLOCK] > 0)
    slot = jnp.arange(5) == c.slot[:, None]
    c.pp = jnp.where(mask[:, None] & slot, jnp.minimum(c.maximum, c.pp + 99), c.pp)


def before_action(c):
    """Tick the opponent at the start of the actor's phase (core.cpp:435–445)."""
    target = foe(c.acting) & (c.hp > 0)
    eighth = c.cap // 8
    poison = c.status[:, POISON] > 0
    if 1954 in c.rules.metadata["bindings"].values():
        # That soul replaces poison with a dedicated phase effect.
        poison &= ~foe(c.has(1954))
    ticks = (c.status[:, BURN] > 0).astype(jnp.int32) + poison + (c.status[:, FROSTBITE] > 0)
    # These are true status losses. Round each eighth separately and preserve
    # the survival check before parasitism, which heals the full nominal tick.
    damage = eighth * ticks
    leech = target & (c.status[:, PARASITE] > 0) & (c.hp > damage)
    c.heal(foe(leech), foe(eighth))
    damage += eighth * leech
    damage += 80 * (c.status[:, BLEED] > 0)
    damage += 50 * c.chance(target & (c.status[:, CONFUSE] > 0), 5)
    c.hp = jnp.where(target, jnp.maximum(0, c.hp - damage), c.hp)


def before_hit(c):
    """Resolve invalidation, then return blind attacks for the hit and red-damage gates."""
    # A skill is either an attack or an attribute skill. Only one of the two
    # 50% checks can fire (core.cpp:698–711), even if both statuses are set.
    impaired = jnp.where(c.attack, c.status[:, BLIND], c.status[:, DAZE]) > 0
    proc = c.chance(c.used & impaired, 50)
    silenced = (c.slot == 4) & (c.status[:, SILENCE] > 0)
    c.blocked |= (c.used & silenced) | (~c.attack & proc)
    attack = c.used & c.attack
    c.aim = jnp.where(attack & (c.status[:, CONFUSE] > 0), c.aim * 0.2, c.aim)
    c.aim = jnp.where(attack & (c.status[:, FLAMMABLE] > 0), c.aim * 0.7, c.aim)
    return c.attack & proc


def attack_damage(raw, amp, status, c=None):
    """Apply the attacker's bonuses and target's vulnerabilities in chain order."""
    if c is not None and "maze_end" in c.rules.book.slots:
        # X_MAZEEND uses dmg_up directly in H_UP before the common bonus.
        raw = jnp.where(foe(c.get("maze_end") > 0), raw * 220 // 100, raw)
    amp = amp + 30 * (status[:, CLIENT_TO_ENGINE[33]] > 0)
    raw = raw * jnp.maximum(0, 100 + amp) // 100
    raw = jnp.where(status[:, CLIENT_TO_ENGINE[14]] > 0, raw * 2, raw)
    raw = jnp.where(status[:, CLIENT_TO_ENGINE[26]] > 0, raw - raw // 2, raw)
    raw = jnp.where(foe(status[:, CLIENT_TO_ENGINE[25]] > 0), raw + raw // 2, raw)
    weak = jnp.clip(foe(status[:, CLIENT_TO_ENGINE[11]]), 0, 5)
    bonus = jnp.array([0, 25, 50, 100, 250, 500])[weak]
    return raw * (100 + bonus) // 100


def end_turn(c):
    """Apply st_tick before expiry hooks. Indices here are client status IDs."""
    status = c.status

    def has(client):
        return status[:, CLIENT_TO_ENGINE[client]] > 0

    live = c.hp > 0
    c.restore(live & has(33), 2)
    c.heal(live & has(34), c.cap // 4)
    # H_HEAL_IN can apply poison before the countdown begins.
    status = c.status
    # 星赎 extends non-limiting conditions before their counters decrease.
    limited = jnp.array([PALSY, CLIENT_TO_ENGINE[32], CLIENT_TO_ENGINE[44]])
    extend = has(38)[:, None] & (status > 0)
    extend = extend.at[:, limited].set(False)
    remaining = jnp.maximum(0, jnp.minimum(127, status + extend) - 1)
    expired = (status > 0) & (remaining == 0)

    # Silence, fire curse and expiring bind are self-sourced. Opponent
    # amplification, submission and reflection cannot modify their source.
    eighth = cut(c.cap // 8, c.percent_resist + c.get("resist_extra") + c.get("resist_bonus"))
    immune = (c.get("immune_extra") > 0) | (c.get("invulnerable") > 0) | (c.get("turn_pink") > 0)
    eighth = jnp.where(live & ~immune, eighth, 0)
    fixed = has(24).astype(jnp.int32) + expired[:, BIND]
    silence = has(30) & foe(live)
    # The host ticks first. Its death can prevent the challenger's silence tick.
    survives = (fixed + silence) * eighth < c.hp + c.barrier
    silence &= (jnp.arange(2) != c.s.challenger) | foe(survives)
    amount = (fixed + silence) * eighth
    absorbed = jnp.minimum(amount, c.barrier)
    c.barrier -= absorbed
    c.hp = jnp.maximum(0, c.hp - (amount - absorbed))

    def ends(client):
        return expired[:, CLIENT_TO_ENGINE[client]] & (c.hp > 0)

    # These replacement conditions have lower client indices, so the
    # original engine has already passed them in its ordered tick loop.
    for source, target in ((15, 5), (22, 2), (27, 1), (39, 29), (40, 30), (43, 15)):
        column = CLIENT_TO_ENGINE[target]
        remaining = remaining.at[:, column].set(jnp.where(ends(source), 2, remaining[:, column]))
    # The tick loop snapshots its bitset. A later curse subtype ticks on
    # this turn only if its bit was present before the replacement.
    curse = ends(23)
    overclock = ends(35)
    for seat in (1 - c.s.challenger, c.s.challenger):
        side = jnp.arange(2) == seat
        target = CLIENT_TO_ENGINE[24] + c.draw_int(curse & side, 3)
        replace = (curse & side)[:, None] & (jnp.arange(status.shape[1]) == target[:, None])
        remaining = jnp.where(replace, jnp.where(status > 0, 1, 2), remaining)
        paralyze = overclock & side
        duration = 1 + c.draw_int(paralyze, 2)
        remaining = remaining.at[:, PALSY].set(jnp.where(paralyze, duration, remaining[:, PALSY]))
    c.status = choose(live, remaining, status)
    down = jnp.stack((ends(27), c.off, ends(27), c.off, ends(15), ends(22)), -1)
    c.change(~c.off, -down.astype(jnp.int32))
