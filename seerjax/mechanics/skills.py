"""Phase bindings for skill effect IDs. Sparse args come from the verified move table."""

import jax.numpy as jnp

from ..engine.context import choose, foe
from ..engine.program import Phase as P
from ..engine.program import Source as S
from .conditions import code, register_status
from .marks import active_marks, clear_pp
from .souls import evolve


def hit_count(frost, boosted, base, step, bonus):
    return (base + frost // step * bonus) * jnp.where(boosted, 2, 1)


def priority_2242(base, pp, maximum):
    """Only the selected move, sampled before this action spends PP."""
    return base + jnp.asarray(pp < maximum, dtype=jnp.int32)


def register(book):
    book.fields(
        "combo",
        "ramp",
        "pierce_hits",
        "absorb",
        "armor",
        "next_drain",
        "heal_mode",
        "drain_mode",
        "pp_mode",
        "counter_status",
        "boost_pct",
        "automatic",
        "reflect_ko",
        "last_damage",
        "extra_fixed",
        "inverted_hits",
        "ramp_special",
    )
    book.fields(
        "turn_drain",
        "turn_extra",
        "turn_amp",
        "attack_immune",
        "turn_prio",
        "turn_pp",
        "turn_guard",
        "turn_curse",
        "turn_lower",
        "turn_siphon",
        "turn_armor",
        "star_control",
        "turn_damage",
        "weak",
        "turn_shield",
        "turn_air",
        "reflect_down",
        timed=True,
    )
    book.fields("next_faint", team=True)
    book.fields("frost", persistent=True)

    @book.on(P.HIT, S.EFFECT, 4)
    def raise_stat(c):
        proc = c.chance(c.hit & c.effect(4), c.arg(4, 1))
        stat = jnp.arange(6) == c.arg(4)[:, None]
        c.change(proc, stat * c.arg(4, 2)[:, None])

    register_order(book)
    register_damage(book)
    register_resources(book)
    register_status(book)
    register_special(book)


def register_order(book):
    @book.on(
        P.PRIORITY,
        S.EFFECT,
        668,
        747,
        779,
        881,
        954,
        1484,
        1487,
        1860,
        2142,
        2143,
        2242,
        2247,
        2298,
        2302,
        2349,
        2476,
    )
    def priority(c):
        has = c.effect
        down = (c.stage < 0).any(-1)
        up = (c.stage > 0).any(-1)
        c.priority += down * (has(747) + 3 * has(881))
        c.priority += foe(up) * (has(668) + 2 * has(779))
        c.priority += has(954) & (c.hp < foe(c.hp))
        c.priority += has(1484) & (c.hp * 2 < c.cap)
        c.priority += has(1487) & (c.guard > 0)
        c.priority += ~up * (has(1860) + 2 * has(2298))
        c.priority += has(2247) & (c.alive == 1)
        c.priority += has(2302) * foe((c.pp < 3).sum(-1))
        c.priority += 3 * (has(2349) & foe(down))
        c.priority += has(2476) * jnp.maximum(0, c.pp[:, 4] - foe(c.pp[:, 4]))
        pp = c.pp[jnp.arange(2), c.slot]
        maximum = c.maximum[jnp.arange(2), c.slot]
        c.priority = jnp.where(has(2242), priority_2242(c.priority, pp, maximum), c.priority)
        c.priority = jnp.where(has(2143), jnp.maximum(0, c.priority), c.priority)
        c.priority = jnp.where(foe(has(2142)), jnp.minimum(0, c.priority), c.priority)
        c.priority -= 3 * (c.get("turn_prio") > 0)

    @book.on(P.BEFORE_USE, S.EFFECT, 1860, 1236)
    def before(c):
        c.deal(foe(c.used & c.attack) & (c.get("turn_curse") > 0), foe(c.cap) // 3)
        c.hit &= (c.hp > 0).all()
        c.sure |= c.effect(1860) & ~(c.stage > 0).any(-1)
        c.sure |= c.get("turn_air") > 0

    @book.on(P.HIT, S.EFFECT, 499, 820, 984, 1203, 1549)
    def next_priority(c):
        hit = c.hit
        c.grant("next_priority", hit & c.last & c.effect(499), c.arg(499))
        c.grant("next_priority", hit & (foe(c.hp) > 0) & c.effect(820), c.arg(820, 1))
        c.grant("next_priority", hit & (foe(c.hp) > 0) & c.effect(984), c.arg(984))
        c.grant("next_priority", hit & (c.dealt < c.arg(1203)) & c.effect(1203), c.arg(1203, 2))
        c.grant("next_priority", hit & c.last & c.effect(1549), c.arg(1549))


def register_damage(book):
    @book.on(P.POWER, S.EFFECT, 2581)
    def alternate_type(c):
        best = c.get("attack_alt") > 0
        alternate = jnp.where(
            c.get("role") == 1, c.rules.element_index[78], c.rules.element_index[74]
        )
        factor = jnp.asarray(c.rules.relations)[alternate, foe(c.element), 0]
        c.factor = jnp.where(best, jnp.maximum(c.factor, factor), c.factor)
        c.set("attack_alt", best & c.strike, c.get("attack_alt") - 1)

    @book.on(
        P.POWER,
        S.EFFECT,
        179,
        567,
        645,
        697,
        699,
        760,
        795,
        882,
        925,
        1357,
        1472,
        1515,
        1568,
        1767,
        1863,
        1874,
        1953,
        2100,
        2157,
        2265,
        2268,
        2352,
        2422,
        2503,
        2531,
        2573,
        2588,
        2589,
    )
    def power(c):
        has = c.effect
        up = (c.stage > 0).any(-1)
        down = (c.stage < 0).any(-1)
        c.bypass |= (
            (c.inverted & (c.pp_before == 0) & has(179)) | has(699) | (c.get("pierce_hits") > 0)
        )
        c.set("pierce_hits", c.strike & (c.get("pierce_hits") > 0), c.get("pierce_hits") - 1)
        c.no_weak |= has(760)
        c.ignore_cap |= has(697)
        c.pierce |= has(1568) | (has(2265) & (c.get("ice") >= 2))
        c.atk_stage = jnp.where(has(1874), jnp.abs(c.atk_stage), c.atk_stage)
        c.atk_stage = jnp.where(
            has(2265) & (c.get("ice") > 0), jnp.maximum(c.atk_stage, 0), c.atk_stage
        )
        c.atk_stage = jnp.where(has(2157), jnp.maximum(c.atk_stage, c.stage[:, 1]), c.atk_stage)
        c.def_stage = jnp.where(has(1767), -jnp.abs(c.def_stage), c.def_stage)
        c.power += c.arg(882) * (c.stage > 0).sum(-1)
        c.power += c.arg(179)
        c.power += 160 * (has(2573) & (c.get("lightning") > 0))
        c.power += c.power * c.arg(925) * (c.hp == c.cap) // 100
        c.power += c.power * c.arg(1953) * foe(down) // 100
        c.power = jnp.where(
            has(645) & (c.hp * c.arg(645) < c.cap), c.power * c.arg(645, 1), c.power
        )
        c.count = jnp.where(
            has(1863), c.arg(1863) + c.arg(1863, 1) * (c.pp < c.maximum).sum(-1), c.count
        )
        c.count = jnp.where(
            has(2268),
            hit_count(
                foe(c.get("frost")), up, c.arg(2268), jnp.maximum(1, c.arg(2268, 1)), c.arg(2268, 2)
            ),
            c.count,
        )
        c.amp += c.arg(1357) * c.last + c.arg(1472) * up * (1 + c.first)
        c.amp += c.arg(2352) * (1 + foe((c.status > 0).any(-1)))
        c.amp += c.arg(1515, 1) * (foe(c.cap) > 1700)
        c.amp += 100 * (has(2100) & (c.guard > 0))
        c.amp += c.arg(2531) * (active_marks(c) > 0).sum()
        ratio = jnp.asarray(c.rules.relations)[foe(c.element), c.element, 0]
        c.amp += 100 * (has(567) & (ratio > 1))
        entries = c.get("entries")
        if not book.openseer_extras:
            entries = jnp.maximum(0, entries - 1)
        repeats = entries // jnp.maximum(1, c.arg(2588, 1))
        c.amp += c.first * jnp.maximum(c.arg(2588, 3), c.arg(2588) - c.arg(2588, 2) * repeats)
        if not book.openseer:
            c.power = jnp.where(has(2589) & (c.get("role") == 0), 0, c.power)
        c.set("ramp", has(795) & c.used, jnp.minimum(100, c.get("ramp") + c.arg(795)))
        c.extra += c.get("ramp") * has(795)
        c.extra += jnp.where(c.get("turn_amp") > 0, c.get("boost_pct"), 0)
        c.extra = jnp.where(c.get("weak") > 0, c.extra // 2, c.extra)
        c.cut = jnp.where(
            foe((has(2503) & (c.get("duel") > 0)) | (c.get("inverted_hits") > 0)), 0, c.cut
        )
        c.set("inverted_hits", c.strike & (c.get("inverted_hits") > 0), c.get("inverted_hits") - 1)
        c.cut += 50 * (c.get("turn_shield") > 0)

    if book.openseer:

        @book.on(P.DAMAGE, S.EFFECT, 2589)
        def alternate_role(c):
            # Move 38567 suppresses the final attack damage of the reserve
            # role at H_BLOCK. It still rolls damage and counts as an attack.
            suppress = c.effect(2589) & (c.soul == 2149) & (c.get("role") == 0)
            c.damage = jnp.where(suppress, 0, c.damage)

    @book.on(P.DAMAGE, S.EFFECT, 624, 741, 766, 811, 816, 1226, 1314, 1794, 1834, 2301, 2316)
    def guard(c):
        incoming = foe(c.damage)
        c.damage = jnp.where(c.get("clamp_red") > 0, jnp.minimum(170, c.damage), c.damage)
        c.damage = jnp.where(foe((c.get("immune_large") > 0) & (incoming > 400)), 0, c.damage)
        c.damage = jnp.maximum(
            0, c.damage - foe((c.get("turn_armor") > 0) * c.get("armor") + c.get("last_damage"))
        )
        c.set("last_damage", incoming > 0, 0)
        absorb = ((c.get("absorb") > 0) | (c.get("convert_damage") > 0)) & (incoming > 0)
        c.heal(absorb, incoming)
        c.set("absorb", absorb, 0)
        reflect = (c.get("reflect_ko") > 0) & (incoming > 0)
        c.deal(reflect, incoming, true=True)
        c.set("reflect_ko", reflect, 0)
        cap = (c.get("turn_charge") > 0) & (incoming > 300)
        c.deal(cap, (incoming - 300) * 70 // 100)
        c.set("turn_charge", cap, 0)
        c.damage = jnp.where(foe(cap), 300, c.damage)
        immune = (c.get("attack_immune") > 0) | ((c.get("turn_guard") > 0) & (c.stage < 0).any())
        c.damage = jnp.where(foe(absorb | reflect | (immune & ~foe(c.bypass))), 0, c.damage)

    if book.openseer_extras:

        @book.on(P.SKILL_EFFECT, S.EFFECT, 514, 977)
        def before_damage(c):
            # Both fractions use HP before the direct attack lands.
            cast = c.hit & ~c.muted
            c.deal(cast & c.effect(514), foe(c.cap - c.hp) * c.arg(514) // 100, percent=True)
            low = c.hp * c.arg(977, 1) < c.cap
            c.drain(cast & c.effect(977), foe(c.cap) * (1 + low) // jnp.maximum(1, c.arg(977)))

    @book.on(
        P.HIT,
        S.EFFECT,
        101,
        456,
        514,
        852,
        894,
        906,
        977,
        1088,
        1120,
        1163,
        1233,
        1241,
        1257,
        1317,
        1323,
        1327,
        1366,
        1515,
        1613,
        1773,
        1867,
        1885,
        2171,
        2354,
        2440,
        2477,
        2589,
    )
    def additions(c):
        has = c.effect
        cast = c.hit
        c.heal(cast & has(101), c.dealt * c.arg(101) // 100)
        if not book.openseer_extras:
            c.deal(cast & has(514), foe(c.cap - c.hp) * c.arg(514) // 100)
        c.heal(cast & has(1317) & c.last, c.cap // 2)
        c.heal(cast & has(2589) & (c.get("role") > 0), c.dealt)
        c.drain(cast & has(1241), c.arg(1241) * (1 + (c.hp * 2 < c.cap)), percent=False)
        c.drain(cast & has(894), c.arg(894) * (1 + (c.hp < foe(c.hp))), percent=False)
        if not book.openseer_extras:
            amount = foe(c.cap) * (1 + (c.hp * c.arg(977, 1) < c.cap)) // jnp.maximum(1, c.arg(977))
            c.drain(cast & has(977), amount)
        use = cast & has(1163)
        pct = jnp.minimum(c.arg(1163, 2), c.arg(1163) + c.arg(1163, 1) * c.get("ramp_special"))
        c.deal(use, (c.stats[:, 3] + c.stats[:, 5]) * pct // 100, percent=True)
        c.set("ramp_special", use, c.get("ramp_special") + 1)
        first = cast & has(1867) & c.first
        c.drain(first, foe(c.cap) // jnp.maximum(1, c.arg(1867)))
        c.grant("attack_immune", first, 1)
        normal = foe((c.status > 0).any(-1))
        c.drain(cast & has(2354) & normal, c.arg(2354), percent=False)
        taken = c.deal(cast & has(2354) & ~normal, c.arg(2354), true=True)
        c.heal(taken > 0, taken, skill=True)
        live = cast & has(2440) & (foe(c.hp) > 0)
        c.heal(live, c.dealt * c.arg(2440) // 100, skill=True)
        c.grant("skill_lock", foe(live & (c.dealt == 0)), foe(c.arg(2440, 1) + 1))
        c.drain(cast & has(1088) & (c.dealt > 300), foe(c.cap) // 3)
        c.drain(cast & has(1257) & ~foe((c.status > 0).any(-1)), foe(c.cap) // 3)
        c.drain(
            cast & has(1613) & ~(c.stage > 0).any(-1),
            c.arg(1613) + c.arg(1613, 1) * c.first,
            percent=False,
        )
        c.drain(
            cast & has(2171),
            (-jnp.minimum(0, c.stage)).sum(-1) * 60 * (1 + foe((c.stage > 0).any(-1))),
        )
        c.drain(
            cast & has(2477), foe(c.status.sum(-1)) * 60 * (1 + (c.priority > 3)), percent=False
        )
        c.deal(cast & has(1773), jnp.maximum(-c.stage, 0).sum() * 70)
        c.deal(cast & has(1515) & (foe(c.cap) < 1700), c.stats[:, 5] * 17 // 100)
        c.guard += jnp.where(cast & has(1120) & (c.dealt < 300), 300, 0)
        gain = c.heal(cast & has(1323), c.dealt // 2)
        c.deal(c.crit, gain)
        amount = c.cap * c.arg(852) // 100 * (1 + (c.hp * c.arg(852, 1) < c.cap))
        gained = c.heal(cast & has(852), amount, skill=True)
        c.deal(gained > 0, gained, percent=True)
        c.set("combo", cast & has(1366, 1233, 906), jnp.minimum(4, c.get("combo") + 1))
        n = c.get("combo")
        c.deal(cast & has(1366), c.dealt * jnp.minimum(3, n) * 33 // 100)
        c.deal(cast & has(906), foe(c.cap) * (5 + 10 * n) // 100)
        c.drain(cast & has(1233), foe(c.cap) * jnp.minimum(10 + 10 * n, 40) // 100)
        c.guard += c.drain(cast & has(1327) & (c.dealt < 200), foe(c.cap) // 3)
        drained = c.drain(cast & has(1885), foe(c.cap) // 3)
        c.afflict(cast & has(1885) & (drained == 0), 19)
        c.deal(cast & has(456) & (foe(c.hp) < c.arg(456)), foe(c.hp), true=True)


def register_resources(book):
    @book.on(
        P.HIT,
        S.EFFECT,
        39,
        47,
        48,
        58,
        165,
        191,
        426,
        478,
        486,
        532,
        570,
        597,
        619,
        663,
        679,
        681,
        693,
        700,
        738,
        792,
        821,
        843,
        871,
        922,
        1027,
        1065,
        1154,
        1226,
        1236,
        1237,
        1284,
        1314,
        1449,
        1475,
        1478,
        1604,
        1647,
        1655,
        1674,
        1693,
        1695,
        1818,
        1821,
        1892,
        1926,
        2021,
        2059,
        2076,
        2099,
        2301,
        2316,
        2576,
        2586,
        971,
        1303,
    )
    def grants(c):
        c.set("pp_mode", c.hit & c.effect(1655), c.move)
        # Durations include this turn, unless explicitly delayed by the binding.
        for i, name in [
            (47, "immune_down"),
            (48, "immune"),
            (191, "reflect"),
            (426, "dodge"),
            (486, "ignore_stages"),
            (597, "turn_drain"),
            (922, "reflect_down"),
            (1027, "turn_fixed"),
            (1154, "turn_extra"),
            (1655, "turn_pp"),
            (2301, "attack_immune"),
            (2316, "turn_guard"),
            (1647, "turn_drain"),
            (1674, "turn_drain"),
            (971, "turn_drain"),
            (2076, "turn_drain"),
            (1892, "turn_drain"),
            (2021, "turn_heal"),
            (532, "heal_hurt"),
            (1065, "heal_hurt"),
            (1695, "heal_hurt"),
            (1693, "turn_damage"),
            (1226, "turn_armor"),
            (1236, "turn_curse"),
            (663, "turn_lower"),
            (1818, "turn_pink"),
            (165, "turn_siphon"),
            (2099, "star_control"),
        ]:
            c.grant(name, c.hit & c.effect(i), c.arg(i))
        for i, name in [(478, "block_status"), (679, "no_heal"), (1449, "no_heal")]:
            c.grant(name, foe(c.hit & c.effect(i)), foe(c.arg(i)))
        for i, name in [
            (843, "priority"),
            (58, "crit"),
            (681, "crit"),
            (681, "turn_air"),
            (693, "turn_amp"),
        ]:
            c.grant(name, c.hit & c.effect(i), c.arg(i) + 1)
        c.set("boost_pct", c.hit & c.effect(693), c.arg(693, 1))
        c.set("armor", c.hit & c.effect(1226), 300)
        c.grant("protected_turns", c.hit & c.effect(821), 2 + c.last)
        c.set("counter_status", c.hit & c.effect(663), code(c.arg(663, 2)))
        c.set(
            "drain_mode",
            c.hit & c.effect(1892, 1647, 971, 2076, 1674, 1303, 597),
            c.move,
        )
        c.set("heal_mode", c.hit & c.effect(532, 1065, 1695), c.move)
        c.set("turn_drain", c.hit & c.effect(1303), 4)
        c.grant("block_once", c.hit & c.effect(570), 1)
        c.grant("absorb", c.hit & c.effect(1314), 1)
        c.grant("charges", c.hit & c.effect(2059), 2)
        c.grant("pierce_hits", c.hit & c.effect(1926), 2)
        c.grant("inverted_hits", c.hit & c.effect(2586), 2)
        c.grant("block_attack", foe(c.hit & c.effect(792) & c.first), 1)
        c.grant("block_status", foe(c.hit & c.effect(1284) & c.first), 2)
        c.grant("skill_lock", foe(c.hit & c.effect(1478)), 3)
        c.set("next_priority", foe(c.hit & c.effect(619)), -2)
        c.restore(c.hit & c.effect(1604), 4)
        c.restore(c.hit & c.effect(1821) & (foe(c.hp) > 0), c.arg(1821))
        drain = foe(c.hit & (c.effect(39) | (c.effect(700) & c.first)))
        c.pp = jnp.maximum(0, c.pp - foe(c.arg(39, 1) + c.arg(700))[:, None] * drain[:, None])
        reset = (c.hit & c.effect(1237)).any()
        clear_pp(c, reset)
        c.stage = jnp.where(reset, 0, c.stage)
        clear = jnp.broadcast_to((c.hit & c.effect(1237)).any(), (2,))
        c.stage = choose(clear, 0, c.stage)
        c.clear_turns(clear)

    @book.on(
        P.HIT,
        S.EFFECT,
        585,
        732,
        733,
        816,
        877,
        885,
        893,
        946,
        962,
        993,
        1001,
        1005,
        1014,
        1054,
        1056,
        1119,
        1217,
        1221,
        1232,
        1238,
        1239,
        1279,
        1283,
        1338,
        1355,
        1359,
        1524,
        1700,
        1711,
        1852,
        1856,
        2169,
        2376,
        710,
        907,
    )
    def stages(c):
        up = (c.stage > 0).any(-1)
        down = (c.stage < 0).any(-1)
        affected = (c.status > 0).any(-1)
        simple = c.effect(
            585, 885, 893, 946, 962, 993, 1001, 1014, 1238, 1283, 1338, 1856, 2169, 2376
        )
        no_verse = c.get("lyric") == 0
        if book.openseer_extras:
            no_verse &= c.soul == 2038
        twice = (
            (c.effect(885) & (c.hp > foe(c.hp)))
            | (c.effect(893) & (c.hp == c.cap))
            | (c.effect(946) & (c.hp < foe(c.hp)))
            | (c.effect(962) & ~up)
            | (c.effect(1001, 993) & foe(affected))
            | (c.effect(1014) & (c.hp * 2 > c.cap))
            | c.effect(1238)
            | (c.effect(1283) & c.first)
            | (c.effect(1338) & foe(down))
            | (c.effect(2376) & no_verse)
        )
        c.boost(c.hit & simple, 1 + twice)
        c.boost(c.hit & c.effect(877) & c.first, 1)
        c.boost(c.hit & c.effect(732) & ~c.crit, 1)
        c.grant("charges", c.hit & c.effect(1355) & c.crit, 1)
        c.boost(c.hit & c.effect(1852) & ~up, 1)
        c.stage = choose(c.hit & c.effect(1852) & up, jnp.minimum(0, c.stage), c.stage)
        c.grant("reflect_ko", c.hit & c.effect(816), 1)
        c.grant("immune_down", c.hit & c.effect(710) & down, 3)
        c.grant("charges", c.hit & c.effect(1700, 1221) & down, 1)
        c.grant("block_next", foe(c.hit & c.effect(1279) & down), 1)
        c.afflict(c.hit & down & c.effect(1054), code(c.arg(1054)))
        c.afflict(c.hit & down & c.effect(1711), 28)
        reverse = c.hit & down & c.effect(1056) & (c.get("lock_down") == 0)
        c.grant("block_status", foe(reverse), foe(c.arg(1056)))
        c.afflict(c.hit & down & c.effect(733), code(c.arg(733)))
        flip = c.hit & c.effect(733, 907, 1054, 1056, 1221, 1232, 1279, 1856)
        send = c.hit & down & c.effect(1232, 1359, 1524)
        reflected = c.change(foe(send), foe(jnp.minimum(c.stage, 0)))
        c.stage = choose(send & c.effect(1359), jnp.maximum(0, c.stage), c.stage)
        c.boost(foe(reflected) & c.effect(1359), c.arg(1359))
        c.heal(foe(reflected) & c.effect(1524), c.cap)
        c.stage = choose(flip & (c.get("lock_down") == 0), jnp.abs(c.stage), c.stage)
        c.stage = choose(
            (c.get("lock_down") == 0) & c.hit & c.effect(710, 1524, 1700, 1711),
            jnp.maximum(0, c.stage),
            c.stage,
        )
        c.grant("block_next", foe(c.hit & c.effect(1217)) & up, 1)
        c.stage = choose(foe(c.hit & c.effect(1217)), jnp.minimum(c.stage, 0), c.stage)
        clear = (c.hit & c.effect(1119)).any()
        c.set("next_priority", c.hit & c.effect(1119) & up.any(), 2)
        c.stage = jnp.where(clear, jnp.minimum(c.stage, 0), c.stage)
        gain = c.heal(c.hit & c.effect(1005), c.cap, skill=True)
        c.deal(c.hit & c.effect(1005), gain)
        low = 2 * c.hp < c.cap
        gain = c.heal(c.hit & c.effect(1239), c.cap // 2, skill=True)
        c.deal(low, gain)

    @book.on(P.AFTER_USE)
    def repeated(c):
        half = c.hp * 2 < c.cap
        r = c.used & (c.get("turn_heal") > 0)
        c.drain(r & half, 350, percent=False)
        c.heal(r & ~half, 350, skill=True)
        c.deal(c.used & (c.get("turn_extra") > 0), 200)
        c.deal(c.used & (c.get("turn_fixed") > 0) & ~(c.stage > 0).any(-1), 300)
        c.deal(c.used & (c.get("turn_damage") > 0), foe(c.cap) // 3)
        drain = c.used & (c.get("turn_drain") > 0)
        mode = c.get("drain_mode")
        source = c.rules.book
        fixed = source.effect(mode, 1892)
        original_full = c.hp == c.cap
        amount = jnp.where(fixed, source.argument(mode, 1892, 1), foe(c.cap) // 3)
        doubled = half & ~source.effect(mode, 1674) & ~source.effect(mode, 597)
        actual = c.drain(drain, amount * (1 + doubled), percent=~fixed)
        extra = (
            source.argument(mode, 1674, 2)
            + source.argument(mode, 1892, 3)
            + source.argument(mode, 1647, 3)
        )
        c.deal(drain & (actual == 0), extra, true=True)
        bench = drain & (c.get("blocked_bench") == 0)
        c.heal_bench(bench & original_full & source.effect(mode, 1303), 100)
        c.heal_bench(bench & (actual == 0), source.argument(mode, 2076, 3))
        mode = c.get("heal_mode")
        recovery = c.used & (c.get("heal_hurt") > 0)
        divisor = sum(source.argument(mode, i, 1) for i in (532, 1065, 1695))
        amount = c.cap // jnp.maximum(1, divisor)
        doubled = c.hp * source.argument(mode, 1065, 2) < c.cap
        doubled &= source.effect(mode, 1065)
        full = (c.hp == c.cap) & source.effect(mode, 1695)
        healed = c.heal(recovery, amount * (1 + doubled), skill=True)
        c.deal(recovery, jnp.where(full, c.cap // 3, healed), percent=True)
        reverse = foe(c.used & ~c.attack) & (c.get("star_control") > 0)
        c.deal(reverse, c.heal(reverse, c.cap // 3, skill=True))
        c.afflict(foe(c.used & c.attack) & (c.get("turn_lower") > 0), c.get("counter_status"))
        c.set("last_damage", c.strike & c.effect(811), c.dealt)

    @book.on(P.BATTLE_END)
    def settlement(c):
        mode = c.get("pp_mode")
        grant = c.get("turn_pp") > 0
        drain = grant * c.rules.book.argument(mode, 1655, 1)
        c.pp = jnp.maximum(0, c.pp - foe(drain)[:, None])
        c.restore(grant, c.rules.book.argument(mode, 1655, 2))
        c.change(c.get("turn_siphon") > 0, [0, 2, 0, 2, 0, 0])
        c.drain((c.get("turn_armor") > 0) & (c.get("armor") == 300) & (c.received == 0), 300)
        c.drain(c.get("next_drain") > 0, foe(c.cap) // 3)
        c.set("next_drain", ~c.off, 0)

    @book.on(P.END, S.EFFECT, 922)
    def reflect_down(c):
        send = (c.get("reflect_down") > 0) & (c.stage < 0).any(-1)
        delta = jnp.minimum(c.stage, 0)
        c.stage = choose(send, c.stage - delta, c.stage)
        c.change(foe(send), foe(delta))


def register_special(book):
    book.fields("drain_buff", "ice_recovery", "blood_price", "blocked_bench", timed=True)
    book.fields("heal_next", "next_no_priority", "next_no_attack", team=True)
    book.fields("next_target", "attack_alt")

    @book.on(P.SELECT, S.EFFECT, 2582)
    def free(c):
        c.free_pp = c.effect(2582)

    @book.on(P.SELECT, S.SOUL, 1862)
    def evolution(c, m):
        ids = c.rules.move_index
        if 37460 not in ids:
            return
        levels = (37460, *range(13739, 13745))
        indices = jnp.array([ids[i] for i in levels])
        evolved = c.rules.move(indices[c.get("guali")])
        c.kit = c.kit.at[:, 4].set(choose(m, evolved, c.kit[:, 4]))

    @book.on(P.ENTER, S.EFFECT, 2415, 2416, 1882, 1702, 2012, 2017)
    def passive(c):
        has = c.rules.book.effect
        locked = c.entered & (c.soul == 2059)
        left = has(c.kit[:, :, 0], 2415).any(-1)
        right = has(c.kit[:, :, 0], 2416).any(-1)
        c.set("window", locked, 3 + left + right)
        c.set("destination", locked, jnp.where(left, 3, 2))
        c.heal(c.entered, c.get("heal_next"))
        c.set("heal_next", c.entered, 0)
        c.grant("no_priority", c.entered, c.get("next_no_priority"))
        c.grant("block_attack", c.entered, c.get("next_no_attack"))
        c.set("next_no_priority", c.entered, 0)
        c.set("next_no_attack", c.entered, 0)

    @book.on(P.LEAVE, S.EFFECT, 1702)
    def handoff(c):
        grant = c.rules.book.argument(c.kit[:, :, 0], 1702, 0).max(-1)
        c.set("heal_next", c.voluntary, grant)

    @book.on(P.SKILL_EFFECT, S.EFFECT, 2163, 2299)
    def dispel_pp(c):
        target = foe(c.hit & c.effect(2163, 2299)) & (c.hp > 0)
        protected = target & (c.get("protected_turns") > 0)
        cleared = c.clear_turns(target)
        count = protected * foe(c.arg(2163))
        pick = c.sample_slots(c.pp > 0, count)
        attack = c.kit[:, :, 2] != 4
        attacks = (cleared & foe(c.effect(2299)))[:, None]
        clear_pp(c, pick | (attacks & (attack | ~attack.any(-1, keepdims=True))))

    @book.on(
        P.AFTER_USE,
        S.EFFECT,
        180,
        781,
        797,
        856,
        879,
        928,
        959,
        1083,
        1139,
        1164,
        1179,
        1343,
        1747,
        1962,
        2269,
        2570,
        2593,
        1803,
        1794,
    )
    def dispel(c):
        cast = c.hit
        has = c.effect
        no_ko = foe(c.hp) > 0
        failed = c.used & c.blocked
        remove = cast & (
            has(180, 781, 797, 856, 879, 928, 959, 1179, 1343, 1747)
            | (has(1083) & c.last)
            | (has(1962) & no_ko)
            | (has(1164) & ~foe((c.stage != 0).any(-1)))
            | (has(1187, 2068) & (c.get("automatic") > 0))
            | (has(2001) & foe((c.stage > 0).any(-1)))
            | (has(2430) & (c.dealt == 0))
        )
        remove |= failed & has(2269, 2570, 2593)
        watch = c.get("watch_clear") > 0
        own = c.get("turn_retaliate") > 0
        both = (cast & has(1139)).any()
        cleared = c.clear_turns(foe(remove) | both)
        success = foe(cleared) & remove
        c.grant("weak", foe(cleared & watch), 3)
        c.afflict(own & foe(cleared), 10, 3)
        c.status = c.status.at[:, 38].set(jnp.where(both, 2, c.status[:, 38]))
        c.set("ice_recovery", cast & has(1139), 2)
        c.grant("block_status", foe(success & has(781)), 2)
        c.grant("no_heal", foe(success & has(797)), foe(c.arg(797)))
        c.grant("absorb", success & has(1343), 1)
        c.grant("next_amp", success & has(1179), 100)
        c.heal(success & has(856), c.cap // 3)
        c.heal((success & has(879)) | (failed & has(2570)), c.cap)
        c.grant("charges", success & has(928, 1747), 1)
        c.boost(success & has(959), 1)
        c.grant("block_once", failed & has(2269), 1)
        c.afflict(failed & has(2593), 9)
        fallback = failed & has(1794)
        if book.openseer_extras:
            fallback |= (
                c.used
                & has(1794)
                & ~c.sure
                & foe((c.get("dodge") > 0) | (c.s.effect("next_dodge") > 0))
            )
        c.grant("incoming_half", fallback, 1)
        c.heal(fallback, c.cap // 2)
        c.heal(failed & has(1803), c.cap * (1 + (c.hp * 2 < c.cap)) // 3)
        c.grant("block_status", foe(failed & has(1803)), foe(2 + (c.hp * 2 > c.cap)))

    @book.on(
        P.HIT, S.EFFECT, 624, 677, 794, 931, 985, 1061, 1099, 1110, 1207, 1398, 1776, 1963, 2580
    )
    def purge(c):
        has = c.effect
        c.grant("drain_buff", c.hit & has(677), 3)
        steal = (c.hit & (has(931, 985, 1207, 1776) | (has(1482) & (c.get("automatic") > 0)))) | (
            c.used & (c.get("drain_buff") > 0)
        )
        invert = c.hit & has(1061, 1110, 1164)
        remove = c.hit & (
            has(453, 624, 794, 766, 1099, 1398)
            | (has(1963) & (foe(c.hp) > 0))
            | (has(2580) & (c.get("role") == 0))
        )
        target = foe(steal | invert | remove) & (c.get("lock_up") == 0)
        up = jnp.maximum(0, c.stage)
        success = foe(target & (up > 0).any(-1))
        c.stage = choose(target, c.stage - up * (1 + foe(invert)[:, None]), c.stage)
        c.change(success & (steal | has(1061)), foe(up) * (1 + has(1207)[:, None]))
        c.grant("turn_armor", success & has(624), 2)
        c.set("armor", success & has(624), 200)
        c.grant("attack_immune", success & has(794), 2)
        c.grant("clamp_red", foe(success & has(766)), 2)
        c.grant("turn_prio", foe(success & has(1207)), 2)
        c.grant("charges", success & has(1099), 1)
        c.grant("block_status", foe(success & has(985)), 3)
        c.grant("blocked_status_once", foe(success & has(1110)), foe(c.arg(1110)))
        c.grant("block_attack", foe(success & has(1776)), 2)
        c.afflict(success & has(453), 28)
        ok = c.afflict(success & has(1398), 10)
        c.afflict(c.chance(c.hit & has(1398) & ~ok, 50), 5)
        clear_pp(c, c.sample_slots(c.pp > 0, foe(success * c.arg(931))))
        clean = c.hit & has(2580) & (c.get("role") > 0) & (c.status > 0).any(-1)
        c.status = choose(clean, 0, c.status)
        c.grant("skill_lock", foe(clean | (has(2580) & success)), 3)
        react = foe(success) & (c.get("watch_stages") > 0)
        ok = c.afflict(react, c.get("counter_kind"))
        c.grant("block_once", react & ~ok & (c.get("counter_kind") == 16), 1)
        c.grant("next_crit", react & ~ok & (c.get("counter_kind") == 9), 2)

    @book.on(
        P.HIT,
        S.EFFECT,
        691,
        1603,
        1925,
        185,
        1719,
        1882,
        2162,
        2231,
        2266,
        2291,
        2292,
        2293,
        2294,
        2300,
        2408,
        2411,
        2574,
        2578,
        2579,
        2581,
        2583,
        2585,
        2587,
        2591,
    )
    def personal(c):
        has = c.effect
        cast = c.hit
        live = foe(c.hp) > 0
        c.pp = jnp.maximum(0, c.pp - foe(cast & has(1603))[:, None])
        c.drain(cast & has(1925), foe(c.cap) // 3)
        c.deal(cast & has(691), foe(c.hp), true=True)
        c.grant("next_guard", cast & has(1882), 1)
        c.set("next_status", cast & has(1882), 31)
        c.set("next_faint", cast & has(2162), code(c.arg(2162)))
        c.set(
            "next_status", foe(cast & ~live & (c.get("next_faint") > 0)), foe(c.get("next_faint"))
        )
        c.set("next_faint", cast & ~live, 0)
        c.set("next_status", foe(cast & has(185) & ~live) & (c.status[:, 28] > 0), 28)
        c.set("next_no_priority", foe(cast & has(2017) & ~live), 1)
        c.set("next_no_attack", foe(cast & has(2012) & ~live), 1)
        c.grant("turn_amp", cast & has(1719) & ~live, 3)
        c.set("boost_pct", cast & has(1719) & ~live, 50 * (1 + c.crit))
        reverse = c.get("reverse") > 0
        c.grant("no_heal", foe(cast & has(2291) & ~reverse), 2)
        c.grant("weak", foe(cast & has(2291) & reverse), 2)
        c.set("reverse", cast & has(2292), 1)
        c.deal(cast & has(2292), jnp.minimum(c.get("blocked_red"), c.cap * 3 // 2))
        c.set("blocked_red", cast & has(2292), 0)
        c.set("reverse", cast & has(2293), 0)
        c.set("path_up", cast & has(2293), 1)
        evolve(c, cast & has(2294))
        c.afflict(cast & has(2300) & (c.dealt == 0), 7)
        frost = c.get("frost") + foe(c.stats[:, 1] * c.arg(2266) // 100)
        c.set("frost", foe(cast & has(2266)) & (c.hp > 0), jnp.minimum(200, frost))
        c.grant("blood_price", cast & has(2231), 2)
        price = c.hurt(c.strike & (c.get("blood_price") > 0) & ~has(2231), c.hp // 2, true=True)
        c.deal(price > 0, price)
        form = c.get("form")
        c.grant("endure", cast & has(2408) & (form == 2), 1)
        c.grant("next_priority", cast & has(2408) & (form == 3), 1)
        reset = cast & has(2411) & live
        if book.openseer_extras:
            reset &= (c.soul == 2059) & (form != 0)
        c.grant("block_attack", foe(reset & (form == 3)), 2)
        c.grant("block_status", foe(reset & (form == 2)), 2)
        c.set("next_status", foe(reset & (form > 0)), foe(jnp.where(form == 2, 6, 7)))
        c.set("form", reset, 0)
        c.set("window", reset, 4)
        c.set("blocked_bench", (cast & has(2574)).any(), 3)
        c.restore(cast & has(2591) & live, 1)
        c.grant("extra_amp", cast & has(2591) & live, 2)
        transfer = cast & has(2578)
        c.set("moon", transfer, foe(c.get("moon")))
        c.set("moon", foe(transfer), 0)
        short = cast & has(2579)
        status = (c.status > 0).any(-1)
        c.status = jnp.maximum(0, c.status - short.any())
        c.afflict(short & status, 16)
        c.afflict(short & foe(status), 7)
        c.grant("moon", foe(short & ~status.any()), foe(1 + c.get("mirrors")))
        actor = cast & has(2581)
        c.set("role", actor, 1 - c.get("role"))
        c.set("attack_alt", actor, 2)
        tao = foe(c.get("tao"))
        c.grant("attack_immune", cast & has(2585) & (tao == 1), 2)
        c.grant("block_once", cast & has(2585) & (tao > 1), 2)
        c.grant("charges", cast & has(2585) & (tao > 1), 2)
        count = (c.status > 0).sum(-1)
        c.grant("stagger", foe(cast & has(2587)), count * 2)
        c.status = choose(foe(cast & has(2587)), 0, c.status)
        c.grant("block_status", foe(cast & has(2583) & (c.get("role") > 0)), foe(1 + (tao > 0)))
        c.afflict(cast & has(2583) & (c.get("role") == 0), jnp.where(tao > 0, 17, 6), 1)

    @book.on(P.END)
    def expire(c):
        c.heal(c.get("ice_recovery") == 1, c.cap)
