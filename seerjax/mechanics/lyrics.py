"""Sung verses and entry-triggered actions of soul 2038."""

import jax.numpy as jnp

from ..engine.context import choose, foe
from ..engine.program import Phase as P
from ..engine.program import Source as S

VERSES = ("verse_1", "verse_2", "verse_3", "verse_4")


def add(c, mask, move):
    if c.rules.book.openseer_extras:
        mask &= c.get("lyric") < 4
    for i, key in enumerate(VERSES):
        chosen = mask & c.rules.book.effect(move, 2372 + i)
        c.set(key, chosen, c.get(key) + 1)
    c.set("lyric", mask, sum(c.get(k) for k in VERSES))


def trigger(c, mask):
    stages, pp, delay, recovery = (c.get(k) for k in VERSES)
    c.boost(mask, stages)
    c.restore(mask, pp)
    if c.rules.book.openseer_extras:
        # Multiple copies of the third verse still apply only one priority penalty.
        penalty = foe(mask & (delay > 0))
        c.set("verse_delay", penalty, 1)
        c.heal(mask & (foe(c.hp) > 0), (c.cap // 6) * recovery)
    else:
        c.set("next_priority", foe(mask), c.get("next_priority") - foe(delay))
        c.heal(mask, c.cap * recovery // 4)


def register(book):
    book.fields(*VERSES, "bequest")
    book.fields("exposed", persistent=book.openseer_extras)
    book.fields("entry_reflect", "next_resist", team=True)
    book.fields("ignore_defense", "burn_counter", timed=True)

    if book.openseer_extras:
        book.fields("verse_delay", team=True)

        @book.on(P.START, S.SOUL, 2038)
        def snapshot(c, m):
            c.set("lyric_snapshot", m, c.get("lyric"))
            c.priority -= c.get("verse_delay")
            c.set("verse_delay", ~c.off, 0)

    @book.on(P.SELECT, S.EFFECT, 2372, 2373, 2374, 2375)
    def opening(c):
        if not book.openseer_extras:
            add(c, c.get("lyric_new") > 0, c.kit[:, 0, 0])

    @book.on(P.ENTER, S.SOUL, 2038)
    def sunrise(c, m):
        active = m & c.entered & foe(c.get("exposed") > 0)
        c.heal(active, c.cap)
        c.restore(active, 100)
        c.grant("reflect", active | (c.entered & (c.get("entry_reflect") > 0)), 1)
        c.set("entry_reflect", c.entered, 0)
        c.set("resist_bonus", c.entered, c.get("next_resist"))
        c.set("next_resist", c.entered, 0)

    @book.on(P.LEAVE, S.SOUL, 2038)
    def sunset(c, m):
        c.set("entry_reflect", c.leaving & m & foe(c.get("exposed") > 0), 1)
        c.set("next_resist", c.leaving & m & (c.hp == 0), c.get("bequest"))

    @book.on(P.PRIORITY, S.EFFECT, 2382)
    def order(c):
        c.priority += c.effect(2382) & foe(c.get("exposed") > 0)

    @book.on(P.BEFORE_USE, S.EFFECT, 2382)
    def aim(c):
        c.sure |= c.effect(2382) & foe(c.get("exposed") > 0)

    @book.on(P.POWER, S.EFFECT, 2377, 999, 2383)
    def damage(c):
        c.power += c.arg(2377) * foe((c.stage < 0).sum(-1))
        c.amp += c.arg(999, 1) * (c.stage > 0).sum(-1)
        c.pierce |= c.effect(2383)
        c.defense_pct -= 25 * (c.get("ignore_defense") > 0)
        c.reduce += c.get("resist_bonus")

    @book.on(P.HIT, S.EFFECT, 1347, 2034, 2384, 955, 1304, 1372, 2378, 2379, 2383)
    def song(c):
        has = c.effect
        target = foe(c.hit & has(1347)) & (c.get("lock_up") == 0) & (c.stage > 0).any(-1)
        c.stage = choose(target, -jnp.abs(c.stage), c.stage)
        c.afflict(foe(target), 3)
        attempt = c.hit & has(2034)
        clear = c.clear_turns(foe(attempt))
        ok = c.afflict(foe(clear), 3)
        c.grant("turn_shield", attempt & ~ok, 2)
        burn = foe(c.hit & has(2384)) & (c.get("exposed") > 0) & (c.status[:, 3] > 0)
        c.status = c.status.at[:, 20].set(jnp.where(burn, c.status[:, 3], c.status[:, 20]))
        c.status = c.status.at[:, 3].set(jnp.where(burn, 0, c.status[:, 3]))
        flip = c.hit & has(955) & (c.stage < 0).any(-1) & (c.get("lock_down") == 0)
        c.stage = choose(flip, jnp.abs(c.stage), c.stage)
        c.drain(flip, 300, percent=False)
        c.grant("ignore_defense", c.hit & has(1304), 3)
        c.grant("burn_counter", c.hit & has(1372), 3)
        c.grant("bequest", c.hit & has(2379), 15)
        c.grant("next_amp", c.hit & has(2383), foe(c.guard) // 50 * 25)
        available = jnp.stack([c.get(k) == 0 for k in VERSES], -1)
        pick = c.hit & has(2378) & available.any(-1)
        if book.openseer_extras:
            pick &= c.soul == 2038
            rank = c.draw_int(pick, available.sum(-1))
            c.set("lyric_new", pick, 1)
            pick &= c.get("lyric") < 4
        else:
            nxt, word = book.draw(c.rng)
            c.rng = jnp.where(pick.any(), nxt, c.rng)
            rank = word % jnp.maximum(1, available.sum(-1))
            c.set("lyric_new", pick, 1)
        selected = (available.cumsum(-1) > rank[:, None]).argmax(-1)
        for i, key in enumerate(VERSES):
            c.set(key, pick & (selected == i), 1)
        c.set("lyric", pick, c.get("lyric") + 1)

    @book.on(P.AFTER_USE, S.SOUL, 2038)
    def counter(c, m):
        counter = (c.get("burn_counter") > 0) & foe(c.used & c.attack)
        ok = c.afflict(counter, 20)
        c.clear_turns(foe(counter & ~ok))
        trigger(
            c,
            m
            & (
                (c.used & (c.get("verse_1") > 0) & foe((c.status > 0).any(-1)))
                | ((c.get("verse_3") > 0) & foe(c.dealt > 0) & foe((c.stage > 0).any(-1)))
                | ((c.get("verse_4") > 0) & c.cleared & foe(c.s.effects[:, c.timers].any(-1)))
            ),
        )
        full = m & c.used & (c.get("lyric") >= 4)
        if book.openseer_extras:
            full = m & c.acting & (c.hp > 0).all() & (c.get("lyric") >= 4)
        unique = sum((c.get(k) > 0).astype(jnp.int32) for k in VERSES)
        c.deal(full, 50 * unique)
        c.heal_bench(full, 50 * (c.get("lyric") - unique))
        for key in VERSES:
            c.set(key, full, 0)
        c.set("lyric", full, 0)
        gained = full & foe(c.get("exposed") > 0)
        add(c, gained, c.kit[:, 3, 0])
        if book.openseer_extras:
            c.set("lyric_new", gained, 1)
        c.set("exposed", foe(full), 1)

    if book.openseer_extras:

        @book.on(P.BATTLE_END, S.SOUL, 2038)
        def low_hp(c, m):
            trigger(c, m & (c.hp > 0) & (c.get("verse_2") > 0) & (c.hp < foe(c.hp)))

    @book.on(P.END, S.SOUL, 2038)
    def finish(c, m):
        live = m & (c.hp > 0)
        if book.openseer_extras:
            # H_TURN_END happens after both the action cost and H_BATTLE_END.
            # The fresh second verse cannot refund the entry action on this turn.
            add(c, live & (c.get("lyric_entry") > 0), c.kit[:, 0, 0])
        else:
            trigger(c, live & (c.get("verse_2") > 0) & (c.hp < foe(c.hp)))
        if book.openseer:
            c.set("lyric_entry", m, 0)
        add(c, live & c.used & ~foe(c.used) & (c.get("lyric_new") == 0), c.move)
