"""Party blessings, their owners' soul marks and the moves that spend them."""

import jax.numpy as jnp

from ..engine.context import choose, foe
from ..engine.program import Phase as P
from ..engine.program import Source as S
from ..engine.state import active_rows, replace_active
from .conditions import code
from .marks import clear_pp


def register(book):
    book.fields("indirect_amp", "indirect_guard")
    register_jasmine(book)
    register_starlight(book)
    register_serenity(book)


def register_jasmine(book):
    """灵茉之芯 belongs to the donor. 芳馨之祝 follows the next fighter."""
    book.fields("jasmine", "fragrance", persistent=True)
    book.fields("next_fragrance", team=True)
    book.fields("bloom_pp", "bloom_divisor")
    book.fields("watch_boost", timed=True)

    @book.on(P.START, S.SOUL, 1825)
    def guard(c, m):
        attack = m & foe(c.attack)
        slot = c.draw_int(foe(attack), 5)
        clear_pp(c, foe(attack)[:, None] & (jnp.arange(5) == slot[:, None]))
        c.set("damage_cap", m, jnp.where(attack, c.cap // 3, 0))
        protect = m & foe(c.skill & ~c.attack)
        c.grant("immune", protect | (c.get("fragrance") > 0), 1)
        c.grant("immune_down", protect, 1)
        c.set("jasmine", m & ~foe(c.skill), jnp.minimum(3, c.get("jasmine") + 1))
        c.set("indirect_amp", m, 10 * c.get("jasmine"))

    @book.on(P.LETHAL, S.SOUL, 1825)
    def bequeath(c, m):
        c.set("next_fragrance", m & c.lethal & (c.hp == 0), 1 + c.get("jasmine"))

    @book.on(P.ENTER, S.SOUL, 1825)
    def inherit(c, m):
        grant = c.entered & (c.get("next_fragrance") > 0)
        c.set("fragrance", grant, c.get("next_fragrance"))
        c.set("next_fragrance", grant, 0)
        c.guard += 500 * grant
        c.barrier += 500 * grant
        c.cap += 500 * (c.entered & (c.get("fragrance") > 0))
        c.grant("immune", c.entered & (c.get("fragrance") > 0), 1)

    @book.on(P.TICK, S.SOUL, 1825)
    def expire(c, m):
        n = c.get("fragrance")
        c.cap -= 500 * (n == 1)
        c.hp = jnp.minimum(c.cap, c.hp)
        c.set("fragrance", n > 0, n - 1)

    @book.on(P.PRIORITY, S.EFFECT, 836)
    def order(c):
        c.priority += c.arg(836) * (c.hp > foe(c.hp))

    @book.on(P.DAMAGE, S.EFFECT, 2124)
    def double(c):
        boosted = (c.stage > 0).any(-1) | foe((c.stage < 0).any(-1))
        c.damage *= 1 + c.chance(c.strike & c.effect(2124), c.arg(2124) * (1 + boosted))

    @book.on(P.HIT, S.EFFECT, 2122, 1726, 939, 1109, 2123, 1680)
    def bloom(c):
        cast = c.hit
        shield = cast & c.effect(2122)
        c.barrier += shield * c.arg(2122)
        c.set("bloom_pp", shield, c.arg(2122, 1))
        steal = cast & c.effect(1726)
        raised = jnp.maximum(0, c.stage)
        up = (raised > 0).any(-1)
        taken = foe(steal) & up & (c.get("lock_up") == 0)
        c.stage = choose(taken, c.stage - raised, c.stage)
        c.change(foe(taken), foe(raised))
        c.grant("turn_prio", taken, foe(c.arg(1726) + 1))
        c.boost(foe(steal) & ~up, -foe(c.arg(1726, 2)))
        late = cast & c.effect(939) & c.last
        amount = c.cap // jnp.maximum(1, c.arg(939))
        c.deal(late, amount, percent=True)
        c.heal(late, amount, skill=True)
        c.set("watch_boost", cast & c.effect(1109), c.arg(1109))
        c.set("bloom_divisor", cast & c.effect(1109), c.arg(1109, 1))
        fifth = cast & c.effect(2123)
        cleared = foe(c.clear_turns(foe(fifth)))
        infected = c.afflict(cleared, 13)
        for count, kind in enumerate((1, 8, 4), 1):
            c.afflict(cleared & (c.get("jasmine") >= count), kind)
        c.drain(fifth & ~infected, foe(c.cap) // jnp.maximum(1, c.arg(2123)))
        c.deal(cast & c.effect(1680) & ~foe((c.status > 0).any(-1)), c.arg(1680), true=True)

    @book.on(P.AFTER_USE, S.EFFECT, 2122, 1109)
    def triggers(c):
        broken = (c.get("bloom_pp") > 0) & (c.barrier == 0)
        c.restore(broken, c.get("bloom_pp"))
        c.set("bloom_pp", broken, 0)
        lost = (c.s.stages > 0).any(-1) & ~(c.stage > 0).any(-1)
        c.drain(
            lost & (c.get("watch_boost") > 0), foe(c.cap) // jnp.maximum(1, c.get("bloom_divisor"))
        )


def register_starlight(book):
    """群芳加护 counts distinct teammates that have appeared in this battle."""
    book.fields("evaded", "attack_layers", "indirect_layers")
    book.fields("switch_bind", "star_delay", timed=True)
    book.fields("next_block", team=True)

    @book.on(P.PRIORITY, S.EFFECT, 1708)
    def delay(c):
        c.priority -= 2 * (c.get("star_delay") > 0)

    @book.on(P.BEFORE_USE, S.SOUL, 2080)
    def dodge(c, m):
        active = c.s.effects[:, c.timers].any(-1)
        c.hit &= ~(foe(m) & active & ~c.sure)

    @book.on(P.POWER, S.SOUL, 2080)
    def amplify(c, m):
        c.generic_amp += 20 * c.get("attack_layers")

    @book.on(P.AFTER_USE, S.SOUL, 2080)
    def starlight(c, m):
        other = (c.kit[:, :, 2] != c.category[:, None]).sum(-1)
        c.heal(m & foe(c.hit), 120 * foe(other))
        missed = m & foe(c.used & ~c.blocked & ~c.hit)
        c.set("evaded", missed, c.get("evaded") + 1)
        c.drain(missed, 120 * c.get("evaded"), percent=False)
        layers = c.s.seen.sum(-1) - 1
        proc = m & c.used.any() & (layers > 0)
        lost = c.hurt(proc | foe(proc), 1)
        for field, unchanged in (("attack_layers", foe(lost) == 0), ("indirect_layers", lost == 0)):
            c.set(field, proc & unchanged, jnp.minimum(layers, c.get(field) + 1))
        c.set("indirect_amp", proc, 20 * c.get("indirect_layers"))

    @book.on(P.HIT, S.EFFECT, 1381, 1800, 1669, 1801, 1708, 1090, 1562)
    def stars(c):
        cast = c.hit
        cleared = foe(c.clear_turns(foe(cast & c.effect(1381))))
        c.grant("reflect", cleared, c.arg(1381))
        layers = c.s.seen.sum(-1) - 1
        guard = (c.alive - 1) * (c.arg(1800) + layers * c.arg(1800, 1))
        drain = (c.s.present.sum(-1) - c.alive) * (c.arg(1800, 2) + layers * c.arg(1800, 3))
        c.grant("indirect_guard", cast & c.effect(1800), guard)
        c.drain(cast & c.effect(1800), drain, percent=False)
        boost = cast & c.effect(1669)
        double = c.chance(boost, c.alive * c.arg(1669, 1))
        c.boost(boost, c.arg(1669) * (1 + double))
        delay = cast & c.effect(1708) & (c.history[:, 2] == 0)
        c.grant("star_delay", foe(delay), foe(c.arg(1708) + 1))
        c.deal(
            cast & c.effect(1801) & (c.s.last[:, 2] == 0),
            foe(c.cap) // jnp.maximum(1, c.arg(1801)),
            percent=True,
        )
        c.set("next_block", foe(cast & c.effect(1090)) & (c.hp == 0), foe(c.arg(1090)))
        success = c.afflict(c.chance(cast & c.effect(1562), c.arg(1562)), code(c.arg(1562, 1)))
        c.grant("switch_bind", success, c.arg(1562, 2) + 1)

    @book.on(P.ENTER, S.EFFECT, 1562, 1090)
    def bind(c):
        c.afflict(foe(c.voluntary) & (c.get("switch_bind") > 0), 14)
        c.grant("block_attack", c.entered, c.get("next_block"))
        c.set("next_block", c.entered, 0)


def register_serenity(book):
    """宁界之律 grants PP-independent choices, including the zero-PP fifth."""
    book.fields("serenity", public=True, persistent=book.openseer)
    book.fields("sanctuary", persistent=True)
    book.fields("preferred_type", "crit_amp", timed=True)
    book.fields("next_pp", "suppress_next", team=True)
    book.fields("repeat_heal", "crit_hits", "foe_passed")

    @book.on(P.ENTER, S.SOUL, 2072)
    def entry(c, m):
        arriving = m & c.entered
        # OpenSeer 2072 retains a full five layers, including those from 天冕奉世.
        c.set("serenity", arriving, jnp.where(c.get("serenity") == 5, 5, 4))
        previous = c.get("previous_slot")
        slot = jnp.maximum(0, previous - 1)
        pp = active_rows(c.s.pp, slot)
        maximum = c.rules.move(active_rows(c.team_builds, slot)[:, 13:])[..., 5]
        transfer = (arriving & (previous > 0))[:, None] & (pp == 0) & (maximum > 0) & (c.pp > 0)
        c.pp = jnp.where(transfer, 0, c.pp)
        pp = jnp.where(transfer, maximum, pp)
        index = c.rules.book.persistent.index("sanctuary")
        charge = c.s.memory[jnp.arange(2), slot, index]
        memory = c.s.memory.at[jnp.arange(2), slot, index].set(
            jnp.minimum(4, charge + transfer.any(-1))
        )
        c.s = c.s._replace(pp=replace_active(c.s.pp, slot, pp), memory=memory)
        grant = c.entered * c.get("next_pp")
        c.pp += c.sample_slots(c.pp < c.maximum, grant)
        c.set("next_pp", c.entered, 0)
        for name in ("silence_damage", "silence_status"):
            c.grant(name, c.entered, c.get("suppress_next"))
        c.set("suppress_next", c.entered, 0)

    @book.on(P.SELECT, S.SOUL, 2072)
    def free(c, m):
        c.free_pp |= m & (c.get("serenity") > 0)

    @book.on(P.START, S.SOUL, 2072)
    def law(c, m):
        n = c.get("serenity")
        c.set("foe_passed", m, ~foe(c.skill))
        c.priority += n * c.attack
        c.grant("immune", (n >= 4) | c.chance((n > 0) & (n < 4), 25 * n), 1)

    @book.on(P.POWER, S.SOUL, 2072)
    def song(c, m):
        n = c.get("serenity")
        protected = c.get("sanctuary") > 0
        empty = (c.pp == 0).sum(-1) * protected
        c.extra += 8 * empty
        c.reduce += 4 * empty + 8 * n * (foe(c.kind) != c.element)
        previous = foe(c.get("previous_slot"))
        kind = foe(active_rows(c.team_builds, jnp.maximum(0, c.get("previous_slot") - 1))[:, 6])
        prefer = (previous > 0) & ((c.get("preferred_type") > 0) | (n == 5))
        alt = c.rules.relations[c.kind, kind, 0]
        c.factor = jnp.where(prefer, jnp.maximum(alt, c.factor), c.factor)

    @book.on(P.END, S.SOUL, 2072)
    def silence(c, m):
        n = c.get("serenity")
        active = m & (n > 0) & (c.hp > 0)
        spend = active & (c.get("foe_passed") > 0)
        c.set("serenity", spend & (n < 5), n - 1)
        applied = c.afflict(spend, 25, 3 + (n == 5))
        c.grant("preferred_type", active & ~applied, 3 + (n == 5))
        c.heal(c.get("repeat_heal") > 0, c.cap, skill=True)
        c.set("repeat_heal", m, 0)

    @book.on(P.SKILL_EFFECT, S.EFFECT, 736, 1485, 2429)
    def silence_foe(c):
        # Test for bonuses and timed effects before this move removes either one.
        target = foe(c.hit & c.effect(736))
        up = (c.stage > 0).any(-1)
        removed = target & up & (c.get("lock_up") == 0)
        c.stage = choose(removed, jnp.minimum(0, c.stage), c.stage)
        c.grant("block_status", removed, foe(c.arg(736)))
        cast = c.hit & c.effect(1485)
        ok = c.afflict(c.chance(cast & foe(up), c.arg(1485)), code(c.arg(1485, 1)))
        c.afflict(c.chance(cast & ~ok, c.arg(1485, 2)), code(c.arg(1485, 3)))
        clear_pp(c, (foe(c.hit & c.effect(2429)) & c.s.effects[:, c.timers].any(-1))[:, None])

    @book.on(P.POWER, S.EFFECT, 2425)
    def final_power(c):
        low = (c.pp <= c.arg(2425, 2)[:, None]).sum(-1) + (
            foe(c.pp) <= c.arg(2425, 2)[:, None]
        ).sum(-1)
        c.extra += c.arg(2425) + c.arg(2425, 3) * low // jnp.maximum(1, c.arg(2425, 1))

    @book.on(P.DAMAGE, S.EFFECT, 1558, 2380)
    def critical(c):
        c.damage *= 1 + (c.crit & (c.get("crit_amp") > 0))
        force = c.crit & (c.get("crit_hits") > 0)
        c.muted &= ~force
        c.set("crit_hits", force, c.get("crit_hits") - 1)

    @book.on(P.HIT, S.EFFECT, 2428, 1558, 2380, 2427, 1909, 2432, 2426)
    def skills(c):
        cast = c.hit
        n = c.get("serenity")
        stacks = c.s.memory[:, :, c.rules.book.persistent.index("sanctuary")].sum(-1)
        c.set("serenity", cast & c.effect(2428) & (stacks > n), jnp.minimum(5, n + stacks))
        c.grant("crit_amp", cast & c.effect(1558), c.arg(1558) + 1)
        c.grant("crit_hits", cast & c.effect(2380), c.arg(2380))
        lost = cast & c.effect(2427)
        ko = cast & c.effect(2426) & (foe(c.hp) == 0)
        c.set("serenity", (lost | ko) & (n < 5), n - n // 2)
        c.grant("block_status", foe(lost), foe(c.get("serenity")))
        c.set("suppress_next", foe(ko), foe(c.get("serenity")))
        recover = cast & c.effect(1909)
        c.set("repeat_heal", recover, c.hp * 100 > c.cap * c.arg(1909, 1))
        c.heal(recover, c.cap, skill=True)
        c.set("next_pp", cast & c.effect(2432) & (c.dealt > 0), c.get("next_pp") + c.arg(2432, 1))
