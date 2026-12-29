"""Carried skills, reserve effects and marks that survive a switch."""

import jax.numpy as jnp

from ..engine.context import choose, foe
from ..engine.program import Phase as P
from ..engine.program import Source as S
from ..engine.state import active_rows, replace_active
from .conditions import CONTROL
from .marks import active_marks


def register(book):
    book.fields("support", "next_kill_heal", "kill_damage", persistent=True)
    book.fields("blessings", "bench_loss", "suppress_hit", "support_armor", team=True)
    book.fields("forest_owner", "forest_hp", team=True)
    book.fields(
        "shelter",
        "watch_attack",
        "watch_fizzle",
        "watch_foe",
        "penalty",
        "random_weak",
        "star_hit",
        "starve",
        "mark_protect",
        "awaken",
        timed=True,
    )

    @book.on(P.OPEN, S.EFFECT, 2556)
    def blessings(c):
        c.set("blessings", c.has(1030), 7)

    @book.on(P.ENTER, S.EFFECT, 2190, 2556)
    def on_entry(c):
        carried = c.rules.book.argument(c.kit[:, :, 0], 2190, 0)
        forest = c.entered & (carried == 11).any(-1) & (c.get("forest_hp") == 0)
        extra = forest * (c.base * 21 // 100)
        c.set("forest_owner", forest, c.s.active)
        c.set("forest_hp", forest, extra)
        c.change_max_hp(c.s.active, extra)
        c.hp += extra
        c.set("blessings", c.entered & (c.soul == 1030), 7)
        c.grant("mark_protect", c.entered, c.get("support_armor"))
        c.set("support_armor", c.entered, 0)

    @book.on(P.START, S.EFFECT, 2528, 2584)
    def start(c):
        recover = c.get("next_kill_heal") > 0
        c.set("kill_damage", recover, c.heal(recover, c.cap))
        c.set("next_kill_heal", recover, 0)
        supported = c.get("support") > 0
        c.grant("immune", supported, 1)
        c.grant("immune_down", supported, 1)
        c.grant("immune_extra", c.get("mark_protect") > 0, 1)
        awake = c.get("awaken") > 0
        c.grant("immune", awake, 1)
        c.grant("immune_down", awake, 1)
        c.grant("crit", awake, 1)
        c.grant("turn_air", awake, 1)
        c.grant("convert_damage", awake, 1)
        c.priority += awake
        c.priority = jnp.where(foe(awake), jnp.minimum(0, c.priority), c.priority)

    @book.on(P.BEFORE_USE, S.EFFECT, 849, 1654)
    def steal(c):
        # Six cyclic orderings give each stat the same marginal probability.
        active = c.used & (c.get("steal_three") > 0)
        start = c.draw_shared(active, 6)
        vec = ((jnp.arange(6) + jnp.int32(start)) % 6 < 3).astype(jnp.int32)
        c.change(active, vec)
        c.change(foe(active), -vec)
        c.muted |= c.used & (c.get("suppress_hit") > 0)
        c.set("suppress_hit", c.used, 0)

    @book.on(P.POWER, S.EFFECT, 2571)
    def power(c):
        target = c.strike & (foe(c.s.active) + 1 == c.get("next_target"))
        c.instakill |= target
        c.set("next_target", target, 0)

    @book.on(P.SKILL_EFFECT, S.EFFECT, 2167)
    def transfer(c):
        stored = c.get("star")
        convert = c.hit & c.effect(2167) & (stored > 0)
        c.afflict(convert, stored, c.arg(2167, 1), convert=True)
        c.drain(convert, foe(c.cap) // jnp.maximum(1, c.arg(2167)))

    @book.on(P.DAMAGE, S.EFFECT, 1717)
    def penalty(c):
        c.damage = jnp.maximum(0, c.damage - 300 * (c.get("penalty") > 0))

    @book.on(P.RECEIVED, S.EFFECT, 1140, 1200, 1296)
    def reaction(c):
        incoming = foe(c.strike)
        affected = (c.get("watch_attack") > 0) & incoming
        ok = c.afflict(affected, 5)
        c.clear_turns(foe(affected & ~ok & (c.get("watch_fizzle") > 0)))
        trigger = incoming & (c.get("shelter") > 0)
        roll = c.draw_shared(trigger, 10)
        c.heal(trigger, 200 + 100 * (roll >= 5) + 100 * (roll >= 8))

    @book.on(
        P.HIT,
        S.EFFECT,
        849,
        1140,
        1200,
        1296,
        1654,
        1717,
        2102,
        2105,
        2168,
        2527,
        2528,
        2532,
        2557,
        2558,
        2571,
        2572,
        2577,
        2584,
        2592,
    )
    def actions(c):
        has = c.effect
        cast = c.hit
        ko = cast & (foe(c.hp) <= 0)
        for eid, name in [
            (849, "steal_three"),
            (1140, "watch_attack"),
            (1200, "watch_attack"),
            (1200, "watch_fizzle"),
            (1296, "shelter"),
            (1717, "watch_foe"),
            (2102, "random_weak"),
            (2168, "star_hit"),
        ]:
            c.grant(name, cast & has(eid), c.arg(eid))
        c.set("suppress_hit", foe(ko & has(1654)), 1)
        c.grant("starve", foe(cast & has(2577)) & (c.status[:, 27] > 0), 5)
        # The pinned model represents 2584 by a persistent support flag.
        c.set("support", ko & has(2584), 1)
        c.set("next_kill_heal", ko & has(2528), 1)
        c.grant("mark_protect", cast & has(2527), active_marks(c).sum() // 5)
        c.grant("immune_extra", c.get("mark_protect") > 0, 1)
        c.deal(c.strike & (c.dealt == 0) & has(2592), c.stats[:, 2])
        turn = has(2557) & cast
        up = has(2558) & cast
        purged = foe(c.clear_turns(foe(turn)))
        reversed = foe(up) & (c.stage > 0).any(-1) & (c.get("lock_up") == 0)
        c.stage = choose(reversed, jnp.minimum(0, c.stage), c.stage)
        for a, b in [(20, 3), (16, 2), (5, 10)]:
            c.afflict(purged | foe(reversed), jnp.where(purged, a, b))
        mark = cast & has(2571) & ~ko & (c.get("lightning") > 0)
        c.set("next_target", mark, foe(c.s.active) + 1)
        c.set("lightning", mark, c.get("lightning") - 1)
        c.set("lightning", ko & has(2572), jnp.minimum(4, c.get("lightning") + 1))
        c.status = c.status.at[:, 32].set(jnp.where(ko & has(2572), 2, c.status[:, 32]))
        dead = c.s.present & (c.s.hp == 0) & ~c.s.vanished
        vanish = foe(cast & has(2105) & ~ko)[:, None] & dead & (dead.cumsum(-1) == 1)
        vanish |= foe(ko & (c.soul == 1862))[:, None] & (
            replace_active(c.s.hp, c.s.active, c.hp) == 0
        )
        c.s = c.s._replace(vanished=c.s.vanished | (vanish & c.s.present))
        bench = (jnp.arange(c.rules.size) != c.s.active[:, None]) & (c.s.hp > 0)
        amount = jnp.minimum(c.get("bench_loss") // 100 * 100, foe(c.cap) // 2)
        drained = c.deal(cast & has(2532) & bench.any(-1), amount)
        hurt = bench & (c.s.hp < c.s.stats[:, :, 0])
        healed = choose(
            drained > 0,
            jnp.minimum(
                c.s.stats[:, :, 0], c.s.hp + drained[:, None] * (hurt & (hurt.cumsum(-1) == 1))
            ),
            c.s.hp,
        )
        c.s = c.s._replace(hp=healed)

    @book.on(P.AFTER_USE)
    def after(c):
        c.grant("penalty", c.used & ~c.attack & foe(c.get("watch_foe") > 0), 3)
        chance = c.used & (c.get("random_weak") > 0)
        index = c.draw_shared(chance, 10)
        c.afflict(chance, jnp.array([1, 2, 3, 4, 10, 11, 12, 14, 15, 18])[index])
        star = c.used & (c.get("star_hit") > 0)
        c.deal(star, 240)
        c.heal(star & (c.get("star") > 0), 240)
        c.heal(c.used & (c.get("support") > 0), c.cap // 4)
        c.deal(c.strike, c.get("kill_damage"))
        c.set("kill_damage", c.strike, 0)
        energy = c.get("star_energy")
        amount = jnp.minimum(energy, jnp.maximum(150, energy * 15 // 100))
        spend = c.used & (c.soul != 1844) & (energy > 0)
        spend &= c.get("blocked_bench") == 0
        c.set("tao", foe(spend) & (c.get("tao") == 1), 2)
        c.deal(spend, amount, true=True)
        c.set("star_energy", spend, energy - amount)
        controlled = (c.status[:, jnp.array(CONTROL)] > 0).any(-1)
        c.set("star_energy", controlled & (c.soul == 1844) & (energy == 0), c.cap)
        convert = (c.get("star_energy") > 0) & (c.status > 0).any(-1)
        c.status = choose(convert, 0, c.status)
        c.status = c.status.at[:, 29].set(jnp.where(convert, 2, c.status[:, 29]))

    @book.on(P.END, S.EFFECT, 2190)
    def wuwei(c):
        kinds = c.rules.book.argument(c.kit[:, :, 0], 2190, 0)
        available = (c.pp > 0) & ((c.soul == 1862) & ~c.used & (c.hp > 0))[:, None]

        def trigger(kind, predicate):
            slots = available & (kinds == kind) & predicate[:, None]
            c.pp = jnp.where(slots, 0, c.pp)
            return slots.any(-1)

        c.grant("skill_lock", foe(trigger(3, (c.status > 0).any(-1))), 2)
        drain = foe(trigger(4, ~foe(c.used)))
        c.pp = jnp.maximum(0, c.pp - drain[:, None] * 2)
        c.clear_turns(foe(trigger(5, foe((c.stage > 0).any(-1)))))
        c.set("next_priority", foe(trigger(6, c.hp < c.cap)), -2)

    @book.on(P.END, S.EFFECT, 2190)
    def forest(c):
        bonus = c.get("forest_hp")
        owner = c.get("forest_owner")
        alive = active_rows(replace_active(c.s.hp, c.s.active, c.hp), owner) > 0
        c.restore_slots(owner, alive & (bonus > 0), 2)
        # The maximum number of pulses is static for this build table.
        for i in range(c.rules.max_hp // 1000):
            trigger = bonus >= 210 * (i + 1)
            heal = trigger & (c.hp > 0)
            c.heal(heal, 100 + c.draw_int(heal, 101))
            strike = trigger & (foe(c.hp) > 0)
            c.deal(strike, 100 + c.draw_int(strike, 101))

    @book.on(P.TICK, S.EFFECT, 2190)
    def expire_forest(c):
        bonus = c.get("forest_hp")
        owner = c.get("forest_owner")
        hp = active_rows(replace_active(c.s.hp, c.s.active, c.hp), owner)
        broken = (bonus > 0) & (hp <= active_rows(c.s.stats, owner)[:, 0] - bonus)
        c.change_max_hp(owner, -bonus * broken)
        c.set("forest_hp", broken, 0)
        c.set("forest_owner", broken, 0)

    @book.on(P.END)
    def ending(c):
        tao = c.rules.book.persistent.index("tao")
        inactive = (jnp.arange(c.rules.size) != c.s.active[:, None]) & (c.s.memory[:, :, tao] == 2)
        loss = jnp.where(inactive, jnp.minimum(c.s.hp, c.s.stats[:, :, 0] // 8), 0)
        c.s = c.s._replace(hp=c.s.hp - loss)
        c.set("bench_loss", ~c.off, c.get("bench_loss") + loss.sum(-1))
        active = c.soul == 1030
        for bit, pair in enumerate(((3, 20), (2, 16), (10, 5))):
            ids = jnp.array(pair)
            used = ((c.get("blessings") & (1 << bit)) != 0) & (c.status[:, ids] > 0).any(-1)
            c.status = c.status.at[:, ids].set(choose(used, 0, c.status[:, ids]))
            c.set("next_priority", used & active, c.get("next_priority") + 1)
            c.set("blessings", used & ~active, c.get("blessings") & ~(1 << bit))
        c.hurt((c.get("starve") > 0) & (c.status[:, 16] == 1), c.hp, true=True)
        awaken = (c.soul == 2146) & (c.get("lightning") == 4)
        c.grant("awaken", awaken, 4)
        c.set("lightning", awaken, 0)
