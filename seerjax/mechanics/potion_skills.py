"""OpenSeer 9417bbca effects for 始祖灵兽, 幻魅灵狐 and 工程型TOH."""

import jax.numpy as jnp

from ..engine.context import choose, foe
from ..engine.program import Phase as P
from ..engine.program import Source as S
from .conditions import code


def register(book):
    if not book.openseer_extras:
        return

    # 761 and 1922 bind to the victim. 1923 instead leaves its user's field
    # when the user switches, even if the opponent stays in battle.
    if "stop_healing" not in book.slots:
        book.fields("stop_healing", timed=True)
    book.public.add("stop_healing")
    book.fields("disable_attribute", "safety_mode", timed=True)
    book.fields("stage_turns", "recover_turns", "drain_turns", timed=True)
    book.fields("stage_source", "recover_source", "drain_source", "repeat_1072", "kill_move")
    book.fields("next_dots", "next_evasion", team=True)

    @book.on(P.BEFORE_USE, S.EFFECT, 1922, 1923)
    def silence(c):
        c.muted |= ~c.attack & (c.get("disable_attribute") > 0)
        c.blocked |= c.attack & foe(c.get("safety_mode") > 0)

    @book.on(P.SKILL_EFFECT, S.EFFECT, 1159, 761, 976, 1922)
    def purge(c):
        hit = c.hit & ~c.muted
        up = jnp.maximum(0, c.stage)
        stolen = foe(hit & c.effect(1159)) & (c.get("lock_up") == 0) & (up > 0).any(-1)
        c.stage = choose(stolen, c.stage - up, c.stage)
        c.change(foe(stolen), foe(up))
        c.grant("charges", foe(stolen), c.arg(1159))
        cleared = c.clear_turns(foe(hit & c.effect(976, 1922)))
        c.grant("blocked_status_once", cleared & foe(c.effect(976)), foe(c.arg(976)))
        # bind_fx extends the timer by one if this skill is used second.
        for eid, name in ((761, "stop_healing"), (1922, "disable_attribute")):
            target = foe(hit & c.effect(eid))
            if eid == 1922:
                target &= cleared
            c.grant(name, target, foe(c.arg(eid) + ~c.first))

    @book.on(P.SKILL_EFFECT, S.EFFECT, 449, 444, 1660)
    def fox(c):
        cast = c.hit & ~c.muted
        sleep = cast & c.effect(449) & foe((c.stage < 0).any(-1))
        c.afflict(c.chance(sleep, c.arg(449)), code(c.arg(449, 1)))
        steal = cast & c.effect(444)
        c.restore(steal, 1)
        attempt = cast & c.effect(1660)
        ok = c.afflict(c.chance(attempt, c.arg(1660)), code(c.arg(1660, 1)))
        loss = steal + (attempt & ~ok) * c.arg(1660, 2)
        c.pp = jnp.maximum(0, c.pp - foe(loss)[:, None])

    @book.on(P.SKILL_EFFECT, S.EFFECT, 1072, 1416, 1923)
    def special(c):
        cast = c.hit & ~c.muted
        uses = c.get("repeat_1072")
        pct = jnp.minimum(c.arg(1072, 2), c.arg(1072) + c.arg(1072, 1) * uses)
        c.deal(cast & c.effect(1072), c.hp * pct // 100, percent=True)
        c.set("repeat_1072", c.used, jnp.where(c.effect(1072), uses + 1, 0))
        c.grant("safety_mode", cast & c.effect(1923), c.arg(1923) + ~c.first)
        sacrifice = cast & c.effect(1416)
        c.hp = jnp.where(sacrifice, 0, c.hp)
        c.deal(sacrifice, c.cap // jnp.maximum(1, c.arg(1416, 1)), percent=True)
        c.set("next_evasion", sacrifice, c.arg(1416))

    @book.on(P.ENTER, S.EFFECT, 1416)
    def evasion(c):
        # 38490 has 100% dodge for the next entrant's first two rounds.
        c.grant("dodge", c.entered, c.get("next_evasion"))
        c.set("next_evasion", c.entered, 0)

    @book.on(P.POWER, S.EFFECT, 118, 2350)
    def power(c):
        low = c.arg(118)
        roll = c.draw_int(c.strike & c.effect(118), c.arg(118, 1) - low + 1)
        c.power = jnp.where(c.effect(118), low + roll, c.power)
        recover = c.hit & ~c.muted & c.effect(2350)
        clean = ~foe((c.stage < 0).any(-1))
        floor = (c.cap - c.hp) * c.arg(2350) // 100 * (1 + clean)
        c.minimum = jnp.where(recover, jnp.maximum(c.minimum, floor), c.minimum)
        c.toh_recover = recover & clean

    @book.on(P.AFTER_USE, S.EFFECT, 2350)
    def repair(c):
        c.heal(c.toh_recover & (c.dealt > 0), c.dealt, skill=True)

    @book.on(P.SKILL_EFFECT, S.EFFECT, 433, 707, 1067)
    def sustain(c):
        # H_DMG_PRE runs on the activating skill itself and on subsequent
        # skills, even on misses. The source move supplies the parameters.
        for eid, prefix in ((433, "stage"), (707, "recover"), (1067, "drain")):
            hit = c.hit & ~c.muted & c.effect(eid)
            c.set(prefix + "_turns", hit, c.arg(eid))
            c.set(prefix + "_source", hit, c.move)
        source = c.get("stage_source")
        delta = jnp.stack([book.argument(source, 433, i) for i in range(1, 7)], -1)
        c.change(c.used & (c.get("stage_turns") > 0), delta)
        source = c.get("recover_source")
        amount = c.cap // jnp.maximum(1, book.argument(source, 707, 1))
        low = c.hp * book.argument(source, 707, 2) < c.cap
        c.heal(c.used & (c.get("recover_turns") > 0), amount * (1 + low), skill=True)
        source = c.get("drain_source")
        active = c.used & (c.get("drain_turns") > 0)
        low = c.hp * book.argument(source, 1067, 2) < c.cap
        c.heal(active & ~low, c.cap // jnp.maximum(1, book.argument(source, 1067, 1)), skill=True)
        c.drain(active & low, foe(c.cap) // jnp.maximum(1, book.argument(source, 1067, 3)))

    @book.on(P.HIT, S.EFFECT, 1156, 1268)
    def arm(c):
        c.set("kill_move", c.hit & c.effect(1156, 1268), c.move)

    @book.on(P.JUDGE, S.EFFECT, 1156, 1268)
    def kill(c):
        # Judge after all three death points, including revives and late KOs.
        move = c.get("kill_move")
        won = (c.hp > 0) & foe(c.hp <= 0)
        refill = won & book.effect(move, 1156)
        c.heal(refill, c.cap, skill=True)
        c.restore(refill, 99)
        c.set("next_dots", won & book.effect(move, 1268), book.argument(move, 1268, 0))
        c.set("kill_move", ~c.off, 0)

    @book.on(P.START, S.EFFECT, 1268)
    def ailments(c):
        # rand_st draws without replacement in client status order. A charge
        # or resistance can stop one attempt without stopping the others.
        count = c.get("next_dots")
        available = jnp.ones((2, 3), bool)
        for i in range(3):
            attempt = count > i
            rank = c.draw_int(attempt, 3 - i) + 1
            selected = available & (available.cumsum(-1) == rank[:, None])
            kinds = jnp.array([1, 2, 5], jnp.int32)
            c.afflict(attempt, code(kinds[jnp.argmax(selected, -1)]))
            available &= ~selected
        c.set("next_dots", ~c.off, 0)

    # The sparring pack already handles these four in the same phases.
    if 494 not in book.supported[S.EFFECT]:

        @book.on(P.POWER, S.EFFECT, 494, 1198)
        def modifier(c):
            c.ignore |= c.effect(494)
            c.amp += c.arg(1198) * ~foe((c.stage < 0).any(-1))

        @book.on(P.HIT, S.EFFECT, 835, 1003)
        def conditions(c):
            flip = c.hit & c.effect(835) & (c.get("lock_down") == 0) & (c.stage < 0).any(-1)
            c.stage = choose(flip, jnp.abs(c.stage), c.stage)
            c.heal(flip, c.cap, skill=True)
            attempt = c.hit & c.effect(1003)
            ok = c.afflict(c.chance(attempt, c.arg(1003)), code(c.arg(1003, 1)))
            c.boost(foe(attempt & ~ok), -foe(c.arg(1003, 2)))
