"""Additional effect handlers for the pinned 6v6 sparring kits."""

import jax.numpy as jnp

from ..engine import bp
from ..engine.context import choose, foe
from ..engine.program import Phase as P
from ..engine.program import Source as S
from ..engine.state import active_rows, replace_active
from .conditions import CONTROL, code, random_pair
from .equipment import INSTANT_KO
from .marks import clear_pp
from .sparring_souls import construct_count, elemental, ice_exit, open_shields, partner


def register(book, *, potion_skills=False):
    if book.openseer_extras:
        # 2093 belongs to the caster. 2469 belongs to both teams. Neither
        # follows the usual pattern of a debuff attached to the current foe.
        book.fields("drain_no_heal", timed=True, public=True)
        book.fields("guiling", team=True, public=True)
        book.public.add("less_heal")

        @book.on(P.MASK, S.EFFECT, 2469)
        def prevent_switch(c):
            c.can_swap &= c.get("guiling") == 0

        @book.on(P.BEFORE_USE, S.EFFECT, 2469)
        def mute(c):
            c.muted |= c.get("guiling") > 0

        @book.on(P.TICK, S.EFFECT, 2469)
        def expire(c):
            c.set("guiling", ~c.off, jnp.maximum(0, c.get("guiling") - 1))

    book.fields(
        "delayed_loss",
        "ramp_stat",
        "crit_step",
        "drain_step",
        "counter_ratio",
        "reverse_guard",
        "stolen_stats",
        "shield_reaction",
        "shield_break",
        "loss_kind",
        "drain_kind",
        "counter_kind_extra",
        "cleanse_kind",
        "transfer_count",
        "surprise",
        "scripture",
        "edict",
        "first_charge",
        "star_chance",
        "star_priority",
        "star_reduction",
        "fire_kill",
        "ghost_gain",
    )
    book.fields(
        "curse_next",
        "slow_next",
        "heal_incoming",
        "pp_incoming",
        "boost_incoming",
        "shock_next",
        "ghost_damage",
        "dream_used",
        "inferno_next",
        team=True,
    )
    book.fields(
        "star_fire",
        "turn_restore",
        "turn_drain_extra",
        "turn_leech",
        "turn_counter",
        "turn_sunder",
        "crit_counter",
        "aegis",
        "no_first",
        "turn_evasion",
        "turn_pp_clear",
        "recoil",
        "guard_limit",
        "turn_damage_limit",
        "turn_blood",
        "turn_sleep",
        "turn_strike",
        "turn_seal",
        "turn_flare",
        "turn_fear",
        "turn_frost",
        "turn_calm",
        "turn_rage",
        "turn_glory",
        "turn_mute",
        "turn_storm",
        "turn_attack_down",
        "turn_stage",
        "turn_weaken",
        "turn_null",
        "turn_drag",
        "turn_binding",
        "turn_struggle",
        "turn_pp_loss",
        "turn_dodge",
        "turn_star",
        "initiative",
        "turn_pp_lock",
        "turn_disarm",
        "turn_rune",
        "turn_disrupt",
        timed=True,
    )
    register_priority(book)
    register_power(book)
    register_stages(book, potion_skills)
    register_resources(book, potion_skills)
    register_status(book)
    register_reactions(book)
    register_special(book)


def register_priority(book):
    @book.on(P.PRIORITY, S.EFFECT, 1002, 1076, 1899, 1904, 1976, 1977, 2000, 2020, 2079, 2155, 2484)
    def priority(c):
        has = c.effect
        raised = foe((c.stage > 0).any(-1))
        count = foe((c.status > 0).sum(-1))
        c.priority += has(1002) & (count > 0)
        c.priority += 2 * (has(1076) & ~raised)
        c.priority += has(1899) * c.get("seals")
        c.priority += 3 * (has(1904) & raised)
        c.priority += has(1976) & (c.get("royal_shield") > 0)
        c.priority += has(1977) & (c.get("royal_barrier") > 0)
        c.priority += has(2000) & raised
        c.priority += 3 * (has(2020) & (c.status > 0).any(-1))
        c.priority += has(2079) & (foe(c.guard) > 0)
        c.priority -= has(2155) & (construct_count(c) < 2)
        c.priority += has(2484) * count
        c.priority += (c.get("initiative") > 0) * c.get("first_charge")
        c.priority += c.attack * c.get("next_surge")
        c.set("next_surge", c.attack, 0)
        bonus = (c.get("star_priority") > 0) & c.attack
        c.priority += 2 * bonus
        c.set("star_priority", bonus, c.get("star_priority") - 1)
        c.priority -= 2 * (c.get("turn_disarm") > 0)
        c.priority = jnp.where(
            (foe(c.get("turn_storm")) > 0) & (c.hp * 10 < c.cap * 3),
            jnp.minimum(c.priority, 0),
            c.priority,
        )

    @book.on(P.BEFORE_USE, S.EFFECT, 726, 1165, 1622, 2000, 2569, 1095)
    def before(c):
        c.sure |= c.effect(2000) & foe((c.stage > 0).any(-1))
        trait = foe((c.team_builds[:, :, 3] == INSTANT_KO).sum(-1))
        c.aim += 100 * trait * c.effect(2569)
        c.blocked |= c.first & c.attack & (foe(c.get("no_first")) > 0)
        c.muted |= (c.get("turn_mute") > 0) | (~c.attack & (c.get("turn_disrupt") > 0))
        debuff = c.used & ~c.attack & (foe(c.get("turn_pp_loss")) > 0)
        loss = 1 + c.draw_int(debuff, 3)
        c.pp = jnp.maximum(0, c.pp - (debuff * loss)[:, None])
        attempt = c.used & ~c.attack & (foe(c.get("turn_null")) > 0)
        failed = c.chance(attempt, 50)
        c.blocked |= failed
        c.grant("incoming_half", foe(attempt & ~failed), 1)


def register_power(book):
    @book.on(
        P.POWER,
        S.EFFECT,
        195,
        494,
        513,
        696,
        921,
        1021,
        1086,
        1098,
        1101,
        1129,
        1172,
        1198,
        1395,
        1508,
        1686,
        1808,
        1857,
        1905,
        1952,
        1976,
        2079,
        2151,
        2152,
        2153,
        2155,
        2179,
        2220,
        2240,
        2393,
        2401,
        2458,
        2486,
        2524,
        2566,
        2569,
    )
    def power(c):
        has = c.effect
        high = foe((c.stage > 0).any(-1))
        raised = (c.stage > 0).any(-1)
        low = c.hp < foe(c.hp)
        c.ignore |= has(195, 494, 1952, 2566)
        c.bypass |= has(1508) & c.first
        c.pierce |= has(2079) & (foe(c.guard) > 0)
        c.guaranteed |= has(1395) & c.first
        sick = (c.status[:, 1:4] > 0).any(-1)
        c.power *= 1 + (has(513) & sick)
        c.status = c.status.at[:, 1:4].set(choose(c.strike & has(513), 0, c.status[:, 1:4]))
        rate = has(696, 1098) & c.strike
        c.set("crit_step", rate, jnp.minimum(5, c.get("crit_step") + 1))
        c.crit_rate += 2000 * c.get("crit_step") * rate
        roll = c.chance(c.strike & has(921, 1129), c.arg(921) + c.arg(1129) * (1 + raised))
        c.extra *= jnp.where(roll, c.arg(921, 1) + c.arg(1129, 1), 1)
        c.grant("block_status", foe(c.strike & has(921) & ~roll), 2)
        c.amp += c.arg(1021) * ~high + c.arg(1086) * low
        c.amp += c.arg(1198) * ~foe((c.stage < 0).any(-1))
        c.amp += (c.arg(1686) + c.arg(1686, 1) * low) * c.first
        c.extra += 100 * (has(1976) & (c.get("royal_shield") > 0))
        c.power += c.power * c.arg(1857) * (1 + foe((c.pp < 2).any(-1))) // 100
        c.defense_pct -= 37 * (has(1905) & (c.get("seals") >= 3))
        c.attack_stat = jnp.where(
            has(2220), jnp.maximum(c.stats[:, 1], c.stats[:, 3]), c.attack_stat
        )
        c.attack_stat = jnp.where(
            has(2524) & high, foe(jnp.maximum(c.stats[:, 1], c.stats[:, 3])), c.attack_stat
        )
        clear = c.strike & has(2240) & (c.status > 0).any(-1)
        c.status = choose(clear, 0, c.status)
        c.power += clear * c.power * c.arg(2240) // 100
        c.extra += foe((c.status > 0).sum(-1)) * c.arg(2486, 1)
        c.amp += has(2401) * c.s.vanished.sum() * 30
        c.extra += 50 * (c.get("turn_rune") > 0) * (c.get("block_status") > 0).sum()
        removed = c.clear_turns(foe(c.strike & has(1808)))
        c.amp += foe(removed) * c.arg(1808)
        weakness = c.strike & has(2458) & (c.factor < 1)
        c.grant("guard_extra", weakness, 1)
        c.set("bonus_pct", weakness, (100 - 100 * c.factor).astype(jnp.int32))
        # The fire counterpart's mark is distinct from 星海之浸.
        c.amp += c.arg(2179) * (foe(c.get("star_fire")) > 0) * (1 + low)
        multi = c.strike & has(1172)
        count = 5 + c.draw_int(multi, 6)
        c.count = jnp.where(multi, count, c.count)
        boosts = sum(c.chance(multi & (i < count), 20).astype(jnp.int32) for i in range(10))
        c.change(multi, boosts[:, None] * jnp.array([1, 0, 0, 0, 1, 1]))
        ice = c.strike & has(1101)
        c.instakill |= ice & (foe(c.get("hope")) < 100)
        shooters = foe((c.team_builds[:, :, 3] == INSTANT_KO).sum(-1))
        c.skip_cost |= c.chance(ice & (shooters > 0), 20 * shooters)
        ice_exit(c, ice & (shooters > 0))
        bits = c.get("constructs")
        inherit = has(2153)
        c.skip_cost |= (has(2151) & c.first) | (inherit & ((bits & 4) != 0))
        c.amp += 50 * ((has(2152) & c.first) | (inherit & ((bits & 8) != 0)))
        powered = has(2155) & (construct_count(c) >= 2)
        c.ignore |= powered
        c.atk_stage = jnp.where(powered, jnp.maximum(0, c.atk_stage), c.atk_stage)
        c.amp += has(2566) * (c.last | (c.get("copy_immunity") > 0)) * (100 + 50 * low)
        c.amp -= 50 * (c.get("turn_attack_down") > 0)

    @book.on(P.DAMAGE, S.EFFECT, 34, 664, 692, 800, 1897)
    def reduce(c):
        ricochet = c.strike & c.effect(34)
        c.damage = jnp.where(ricochet, c.history[:, 2] * c.arg(34), c.damage)
        c.grant("silence_damage", foe(c.strike & c.first & c.effect(664)), 1)
        c.damage = jnp.where(c.get("silence_damage") > 0, 0, c.damage)
        reflect = foe(c.crit) & (c.get("crit_counter") > 0)
        c.deal(reflect, foe(c.damage), true=True)
        c.damage = jnp.where(foe(reflect), 0, c.damage)
        c.max_damage = jnp.where(c.get("guard_limit") > 0, 250, c.max_damage)
        c.damage = jnp.where(
            (c.get("turn_damage_limit") > 0) & ~c.ignore_cap, jnp.minimum(200, c.damage), c.damage
        )
        half = (c.get("star_reduction") > 0) & foe(c.damage > 0)
        c.damage = jnp.where(foe(half), c.damage // 2, c.damage)
        c.set("star_reduction", half, c.get("star_reduction") - 1)

    @book.on(
        P.HIT,
        S.EFFECT,
        774,
        812,
        837,
        869,
        1082,
        1133,
        1206,
        1229,
        1249,
        1450,
        1607,
        1641,
        1709,
        1791,
        1792,
        1858,
        1903,
        1977,
        2253,
        2483,
        2566,
    )
    def damage(c):
        hit, has = c.hit, c.effect
        low = c.hp * 2 < c.cap
        high = c.hp > foe(c.hp)
        amount = (c.stage == foe(c.stage)).sum(-1) * c.arg(1133, 1)
        c.deal(hit & has(1133), amount)
        c.deal(hit & has(774) & high, foe(c.cap) // 3, percent=True)
        c.deal(hit & has(1229) & high, c.hp // 3, percent=True)
        c.deal(hit & has(1082) & (c.dealt < 300), c.cap * 30 // 100, percent=True)
        c.deal(hit & has(1607) & (foe(c.hp) > 0), c.cap // 3, percent=True)
        c.deal(hit & has(1977) & (c.get("royal_barrier") > 0), c.cap // 3, percent=True)
        c.deal(hit & has(2483), foe((c.status > 0).sum(-1) * c.cap) * 30 // 100, percent=True)
        c.drain(hit & has(1450), 250 * (1 + foe((c.pp < 2).any(-1))), percent=False)
        c.drain(hit & has(1903), c.get("seals") // 2 * 221, percent=False)
        drain = hit & has(837)
        c.drain(drain, 300 + c.get("drain_step") * 100, percent=False)
        c.set("drain_step", drain, jnp.minimum(2, c.get("drain_step") + 1))
        use = hit & has(869, 1206)
        base = jnp.where(has(869), c.stats[:, 5], c.cap)
        pct = c.arg(869) + c.arg(1206) + 10 * c.get("ramp_stat")
        limit = c.arg(869, 2) + c.arg(1206, 2)
        c.deal(use, base * jnp.minimum(limit, pct) // 100, percent=True)
        c.set("ramp_stat", use, c.get("ramp_stat") + 1)
        recover = hit & (has(1249) | (has(1641) & (c.stage > 0).any(-1)))
        gained = c.heal(recover, c.dealt * (c.arg(1249) + c.arg(1641)) // 100, skill=True)
        c.deal((has(1249) & foe((c.status > 0).any(-1))) | (has(1641) & low), gained, percent=True)
        ring = hit & has(1709, 2566)
        loss = c.deal(ring, foe(c.cap) // 3, percent=True)
        c.heal(ring & (foe(c.hp) > 0), loss, skill=True)
        c.grant("reflect", hit & has(2566) & (c.first | (c.get("copy_immunity") > 0)), 2)
        shields = c.guard.sum()
        c.deal(hit & has(1791), jnp.where(shields > 600, shields, shields // 2), percent=True)
        c.guard = jnp.where((hit & has(1791)).any(), 0, c.guard)
        amount = 150 * (1 + (c.guard == 0))
        elemental(c, hit & has(1792), amount, 69)
        c.guard = jnp.where(hit & has(1792), jnp.maximum(c.guard, amount), c.guard)
        elemental(c, hit & has(2253), jnp.abs(c.hp - foe(c.hp)), 226)
        categories = (
            (c.stage > 0).any(-1).astype(jnp.int32) + (c.stage < 0).any(-1) + (c.status > 0).any(-1)
        )
        c.deal(hit & has(1858), jnp.maximum(categories, c.get("courage")) * 50)
        c.set("loss_kind", hit & has(812), jnp.maximum(0, c.stage[:, 4]))


def register_stages(book, potion_skills):
    @book.on(
        P.HIT,
        S.EFFECT,
        485,
        805,
        994,
        1012,
        1044,
        1055,
        1123,
        1147,
        1180,
        1216,
        1287,
        1897,
        1974,
        1978,
        2470,
        1979,
    )
    def remove(c):
        hit, has = c.hit, c.effect
        steal = has(1012, 1044, 1123, 1180, 1287)
        flip = has(1216)
        purge = has(485, 805, 994, 1055, 1897, 1974, 1978, 1979)
        purge |= (has(1147) & (foe(c.hp) > 0)) | (has(2470) & ~(c.stage < 0).any(-1))
        up = jnp.maximum(0, c.stage)
        raised = up.any(-1)
        target = foe(hit & (purge | steal | flip)) & raised & (c.get("lock_up") == 0)
        ok = foe(target)
        c.stage = choose(target, c.stage - up * (1 + foe(flip)[:, None]), c.stage)
        c.change(ok & steal, foe(up))
        c.heal(ok & has(485, 1216), c.cap, skill=True)
        c.restore(ok & has(1216, 1974), 100)
        c.set("pp_incoming", ok & has(1979), 1)
        c.grant("next_priority", ok & has(994), 3)
        c.guard += (ok & has(1012)) * 300
        c.grant("extra_amp", ok & has(1044), 3)
        c.grant("block_attack", foe(ok & has(1055)), 2)
        c.grant("priority", ok & has(1123), 2)
        c.grant("crit", ok & has(1180), 3)
        c.grant("incoming_half", ok & has(1287), 1)
        cap, heal = 2, 2
        if book.openseer_extras:
            cap = foe(c.arg(1897) + ~c.first)
            heal = foe(c.arg(1897, 2) + ~c.first)
        c.grant("turn_damage_limit", foe(ok & has(1897)), cap)
        c.grant("less_heal", foe(hit & has(1897)) & ~raised, heal)
        attempt = ok & has(1978)
        c.deal(attempt & ~c.afflict(attempt, code(c.arg(1978, 1))), c.cap // 3, percent=True)
        clear_pp(c, c.sample_slots(c.pp > 0, 2 * foe(ok & has(805))))

    @book.on(P.HIT, S.EFFECT, 835, 1043, 1115, 1167, 1441, 1876, 2470, 2565, 2568)
    def cleanse(c):
        has = c.effect
        down = jnp.minimum(c.stage, 0)
        active = c.hit & (down < 0).any(-1) & (c.get("lock_down") == 0)
        send = active & has(1876)
        ok = foe(c.change(foe(send), foe(down)))
        c.grant("block_next", foe(ok & has(1876)), 1)
        flip = has(835, 1043, 2568)
        remove = active & (flip | has(1115, 1167, 1441, 1876, 2470, 2565))
        c.stage = choose(remove, c.stage - down * (1 + flip[:, None]), c.stage)
        c.heal(active & has(835, 1167), c.cap, skill=True)
        c.grant("convert_damage", active & has(1043), 2)
        c.grant("block_once", active & has(1115), 1)
        c.set("blocked_status_once", foe(active & has(2568)), 1)
        clear_pp(c, c.sample_slots(c.pp > 0, 2 * foe(active & has(1441))))
        c.clear_turns(foe(c.hit & has(2565) & (~active | (c.get("copy_immunity") > 0))))

    @book.on(
        P.HIT, S.EFFECT, 433, 448, 709, 784, 911, 1122, 1209, 1215, 1326, 1397, 1901, 2367, 2459
    )
    def stages(c):
        has, hit = c.effect, c.hit
        ko = hit & (foe(c.hp) == 0)
        c.change(ko & has(709), jnp.maximum(c.stage, 0))
        c.change(ko & has(784), foe(jnp.maximum(c.stage, 0)))
        up = (c.stage > 0).any(-1)
        twice = (
            (has(911) & up)
            | (has(1326) & (c.guard > 0))
            | (has(1397) & (2 * c.hp < c.cap))
            | (has(1901) & (c.get("seals") >= 3))
            | (has(2367) & (c.status > 0).any(-1).all())
        )
        c.boost(hit & has(911, 1326, 1397, 1901, 2367), 1 + twice)
        if not potion_skills:
            c.set("turn_stage", hit & has(433), c.arg(433))
            c.set("stolen_stats", hit & has(433), c.move)
        c.set("turn_weaken", hit & has(448), c.arg(448))
        weaken = hit & has(1122)
        lower = c.boost(foe(weaken), -1)
        c.afflict(weaken & ~foe(lower), code(c.arg(1122, 1)))
        shield = foe(hit & has(1215)) & (c.guard > 0)
        c.boost(shield, -1 - (c.hp > foe(c.hp)))
        c.guard = jnp.where(shield, 0, c.guard)
        reset = hit & has(1209)
        c.deal(reset, jnp.abs(c.stage).sum() * c.arg(1209))
        c.stage = jnp.where(reset.any(), 0, c.stage)
        swap = (hit & has(2459))[:, None] & (c.stage < foe(c.stage))
        c.stage = jnp.where(swap | foe(swap), foe(c.stage), c.stage)
        c.grant("block_once", hit & has(2459) & foe((c.stage < 0).any(-1)), 1)
        c.grant("next_amp", hit & has(2459) & (c.stage > 0).any(-1), 150)
        ghost = hit & has(2367)
        sick = (c.status > 0).any(-1)
        c.grant("skill_lock", foe(ghost) & sick, 2)
        c.heal(ghost & sick, c.cap // 4)
        c.heal_bench(ghost & sick, c.cap // 4)
        c.status = jnp.where(ghost.any(), 0, c.status)

    @book.on(
        P.HIT,
        S.EFFECT,
        889,
        913,
        942,
        945,
        950,
        1034,
        1138,
        1297,
        1399,
        1414,
        1688,
        1756,
        1859,
        1877,
        1878,
        1900,
        1922,
        1979,
        2226,
    )
    def purge(c):
        hit, has = c.hit, c.effect
        clear = hit & has(
            889,
            913,
            942,
            945,
            950,
            1034,
            1138,
            1297,
            1399,
            1756,
            1859,
            1877,
            1878,
            1900,
            1922,
            1979,
        )
        if potion_skills:
            clear &= ~has(1922)
        affected = jnp.stack([c.get(k) > 0 for k in c.rules.book.durations]).any(0)
        both = hit & has(1414, 1688)
        removed = c.clear_turns(foe(clear) | both.any())
        ok = clear & foe(removed)
        c.afflict(ok & has(889), code(c.arg(889)))
        c.grant("next_amp", ok & has(913), 100)
        c.drain(ok & has(942), foe(c.cap) // 3)
        c.heal(ok & has(945), c.cap, skill=True)
        c.grant("dodge", ok & has(950), 2)
        c.grant("attack_immune", ok & has(1034), 2)
        attempt = ok & has(1138)
        success = c.afflict(c.chance(attempt, c.arg(1138)), code(c.arg(1138, 1)))
        c.afflict(attempt & ~success, code(c.arg(1138, 3)))
        storm = ok & has(1297, 1399, 1900)
        failed = storm & ~c.afflict(storm, code(c.arg(1297) + c.arg(1399) + c.arg(1900)))
        c.drain(failed & has(1297), foe(c.cap) // 4)
        c.grant("charges", failed & has(1399), 1)
        c.afflict(jnp.broadcast_to((hit & has(1414)).any() & removed.any(), (2,)), 25)
        reset = hit & has(1688)
        triggered = reset & (removed.any() | (c.stage > 0).any())
        c.stage = jnp.where(reset.any(), jnp.minimum(c.stage, 0), c.stage)
        c.drain(triggered, foe(c.cap) // 3)
        c.afflict(triggered, 11)
        clean = hit & has(2226) & (c.status > 0).any()
        c.status = jnp.where(clean.any(), 0, c.status)
        c.grant("block_once", clean, 1)
        drowsy = c.afflict(ok & has(1756), 8)
        c.set("blocked_status_once", foe(hit & has(1756) & ~drowsy), 1)
        c.deal(hit & has(1859) & (ok | (c.get("courage") >= 7)), 250, true=True)
        c.heal(hit & has(1877), 300, skill=True)
        c.drain(ok & has(1877), 300, percent=False)
        c.drain(hit & has(1878) & ~foe(affected), foe(c.cap) // 3)
        c.set("seals", hit & has(1900) & ~foe(affected), jnp.minimum(6, c.get("seals") + 1))
        c.grant("turn_disrupt", foe(ok & has(1922)), 1)
        c.set("heal_incoming", ok & has(1979), 1)


def register_resources(book, potion_skills):
    @book.on(
        P.HIT,
        S.EFFECT,
        43,
        57,
        67,
        87,
        540,
        571,
        707,
        717,
        723,
        761,
        770,
        776,
        796,
        855,
        864,
        920,
        923,
        934,
        1019,
        1121,
        1156,
        1212,
        1218,
        1258,
        1265,
        1351,
        1531,
        1736,
        1751,
        1779,
        1785,
        1793,
        1935,
        1960,
        1979,
        1980,
        2075,
        2093,
        2098,
        2116,
        2144,
        2280,
        2479,
    )
    def grant(c):
        has, hit = c.effect, c.hit
        ko = hit & (foe(c.hp) == 0)
        live = hit & ~ko
        for eid, name in (
            (57, "turn_restore"),
            (717, "turn_drain_extra"),
            (1785, "turn_drain_extra"),
            (2093, "turn_drain_extra"),
            (796, "turn_leech"),
            (923, "turn_blood"),
            (1531, "turn_strike"),
            (2479, "turn_storm"),
        ):
            c.grant(name, hit & has(eid), c.arg(eid))
        c.set("drain_kind", hit & has(57, 717, 1785, 2093), c.move)
        if not potion_skills:
            c.grant("turn_restore", hit & has(707), c.arg(707))
            c.set("drain_kind", hit & has(707), c.move)
            c.grant("stop_healing", foe(hit & has(761)), 1)
        refill = c.off if potion_skills else (ko & has(1156))
        c.heal(
            hit & (has(43) | (has(770) & foe((c.status > 0).any(-1)))) | refill,
            c.cap,
            skill=True,
        )
        c.restore((hit & has(87)) | refill, 100)
        c.set("curse_next", foe(ko & has(67)), 1)
        c.grant("crit", hit & has(540) & c.last, 2)
        c.set(
            "delayed_loss", foe(hit & has(571)) & (c.get("delayed_loss") == 0), foe(c.arg(571)) + 1
        )
        c.set("next_priority", foe(hit & has(723) & c.last), -3)
        c.grant("extra_amp", hit & has(776), 3)
        c.set("counter_ratio", hit & has(855), c.arg(855))
        c.grant("recoil", live & has(864), 2)
        c.grant("next_amp", live & has(920), 100)
        c.set("slow_next", foe(ko & has(934)), 2)
        c.grant("block_status", foe(hit & has(1019) & (c.dealt > 300)), 2)
        c.grant("half_extra_once", hit & has(1121), 1)
        c.set("boost_incoming", hit & has(1212), 2)
        c.grant("next_guard", hit & has(1212), 1)
        c.hp = jnp.where(hit & has(1212, 1979), 0, c.hp)
        initiate = (live & has(1218)) | (hit & has(2098))
        c.grant("initiative", initiate, 3)
        c.set(
            "first_charge",
            initiate,
            c.arg(1218, 1) + c.arg(2098, 1) + (has(2098) & (c.priority > 0)),
        )
        c.grant("charges", hit & has(1258) & (c.dealt > 300), 1)
        c.grant("incoming_half", hit & has(1265), 1)
        c.barrier += 350 * (hit & has(1351))
        c.set("shield_break", hit & has(1351), 1)
        exhausted = foe(hit & c.last & has(1736))
        c.pp = jnp.maximum(0, c.pp - 3 * (exhausted[:, None] & (jnp.arange(5) == c.slot[:, None])))
        c.guard += 400 * (hit & has(1751))
        c.set("shield_reaction", hit & has(1751), c.move)
        c.set("transfer_count", hit & has(1779), 2)
        c.set("reverse_guard", hit & has(1793), 1)
        c.grant("reflect_once", hit & has(1935), 1)
        c.grant("lock_up", ko & has(1960), c.arg(1960))
        c.grant("reflect", hit & has(1980) & (c.dealt < 280), 2)
        c.grant("lock_down", foe(live & has(2075)), 3)
        c.grant("stop_healing", foe(hit & has(2116) & c.first), 2)
        c.grant("skill_lock", (hit & has(2144)).any(), 3)

    @book.on(P.ENTER, S.EFFECT, 67, 934, 1212, 1779, 1979, 2551)
    def handoff(c):
        curse = c.entered & (c.get("curse_next") > 0)
        c.change_max_hp(c.s.active, -(curse * (c.base // 3)))
        c.hp = jnp.minimum(c.hp, c.cap)
        c.grant("turn_disarm", c.entered, c.get("slow_next"))
        c.heal(c.entered & (c.get("heal_incoming") > 0), c.cap)
        c.restore(c.entered & (c.get("pp_incoming") > 0), 100)
        assist = c.entered & (c.get("boost_incoming") > 0)
        c.grant("turn_amp", assist, 2)
        c.set("boost_pct", assist, 50)
        trap = foe(c.entered) & (c.get("transfer_count") > 0)
        c.drain(trap, foe(c.cap) // 3)
        c.set("transfer_count", trap, c.get("transfer_count") - 1)
        c.grant("turn_disrupt", c.entered, c.get("shock_next"))
        for name in (
            "curse_next",
            "slow_next",
            "heal_incoming",
            "pp_incoming",
            "boost_incoming",
            "shock_next",
        ):
            c.set(name, c.entered, 0)

    @book.on(P.AFTER_USE, S.EFFECT, 57, 707, 717, 923, 1531, 1785, 2093, 2280)
    def regen(c):
        source = c.rules.book
        mode = c.get("drain_kind")
        low = c.hp * 2 < c.cap
        heal = c.used & (c.get("turn_restore") > 0)
        c.heal(heal, c.cap * (1 + (low & source.effect(mode, 707))) // 3, skill=True)
        active = c.used & (c.get("turn_drain_extra") > 0)
        full = c.hp == c.cap
        amount = foe(c.cap) * (1 + (low & source.effect(mode, 2093))) // 3
        got = c.drain(active, amount)
        c.heal(active & low & source.effect(mode, 717), got, skill=True)
        c.heal_bench(active & full & source.effect(mode, 1785), 100)
        failed = active & (got == 0) & source.effect(mode, 2093)
        if book.openseer_extras:
            c.grant("drain_no_heal", failed, source.argument(mode, 2093, 3) + ~c.first)
        else:
            c.grant("stop_healing", foe(failed), 2)
        c.drain(c.used & c.first & (c.get("turn_blood") > 0), 300, percent=False)
        c.deal(c.used & (c.get("turn_strike") > 0), 300)
        c.grant("skill_lock", foe(c.used & ~c.hit & c.effect(2280)), 2)

    @book.on(P.END, S.EFFECT, 433, 448, 571, 796, 812, 1751, 1351)
    def regen_end(c):
        delta = jnp.stack(
            [c.rules.book.argument(c.get("stolen_stats"), 433, i) for i in range(1, 7)], -1
        )
        c.change(c.get("turn_stage") > 0, delta)
        c.boost(foe(c.get("turn_weaken") > 0), -1)
        delay = c.get("delayed_loss")
        c.hurt(delay == 1, 500)
        c.set("delayed_loss", delay > 0, delay - 1)
        c.drain(c.get("turn_leech") > 0, foe(c.hp) // 4)
        c.deal(c.get("loss_kind") > 0, c.get("loss_kind") * foe(c.cap) // 4, percent=True)
        c.set("loss_kind", ~c.off, 0)
        c.grant("block_once", (c.get("shield_break") > 0) & (c.barrier == 0), 1)
        c.set("shield_break", c.barrier == 0, 0)
        move = c.get("shield_reaction")
        broken = (move > 0) & (c.guard == 0)
        arg = c.rules.book.argument
        c.deal(broken, arg(move, 1751, 1))
        c.afflict(c.chance(broken, arg(move, 1751, 2)), code(arg(move, 1751, 3)))
        c.set("shield_reaction", broken, 0)


def register_status(book):
    @book.on(
        P.HIT,
        S.EFFECT,
        966,
        1003,
        1035,
        1058,
        1364,
        1600,
        1762,
        1799,
        1823,
        1843,
        1895,
        1952,
        2165,
        2173,
        2200,
        2471,
        2478,
        2482,
        2549,
    )
    def status(c):
        hit, has = c.hit, c.effect
        primary = (966, 1003, 1035, 1058, 1600, 1823, 2471)
        low = c.hp < foe(c.hp)
        attempt = hit & (
            has(*primary)
            | (has(1762, 2478) & low)
            | (has(1799) & c.last)
            | (has(1843) & (c.dealt > c.arg(1843)))
            | (has(2549) & c.first)
            | (has(1952) & foe((c.stage > 0).any(-1)))
        )
        kind = sum(c.arg(i, 1) for i in (*primary, 1762, 2478, 1799, 2549, 1952)) + c.arg(1843, 2)
        attempt = c.chance(attempt, jnp.where(has(966, 1035), 80, 100))
        applied = c.afflict(attempt, code(kind))
        failed = hit & ~applied
        c.boost(failed & has(966), 1)
        c.boost(foe(failed & has(1003)), -1)
        c.grant("turn_frost", failed & has(1035), 3)
        c.grant("block_attack", foe(failed & has(1058)), 2)
        c.grant("crit", failed & has(1600), 3)
        c.grant("turn_flare", applied & has(1600), 2)
        c.grant("next_priority", failed & has(1762), 1)
        c.grant("deny_attack", foe(failed & has(1799) & c.last), 1)
        retry = failed & has(1823)
        c.change(retry & ~c.afflict(retry, 13), [0, 1, 1, 1, -1, 1])
        c.clear_turns(foe(failed & has(2471)))
        c.status = c.status.at[:, 36].set(jnp.where(failed & has(2471), 2, c.status[:, 36]))
        c.grant("turn_calm", failed & has(2549) & c.first, 1)
        curse = hit & has(1364)
        kinds = jnp.array([3, 1, 2, 20, 16, 13])
        first = c.draw_int(curse, 6)
        second = c.draw_int(curse, 5)
        a, b = kinds[first], kinds[second + (second >= first)]
        ok = c.afflict(curse, a) & ((a == 16) | (a == 20))
        ok |= c.afflict(curse, b) & ((b == 16) | (b == 20))
        c.grant("block_status", foe(curse & ~ok), 2)
        poison = hit & has(1895)
        c.afflict(poison & (c.drain(poison, 300, percent=False) == 0), 21)
        transfer = hit & has(2165, 2173)
        count = foe((c.status > 0).sum(-1))
        c.status = choose(transfer, jnp.maximum(c.status, foe(c.status)), c.status)
        c.status = choose(foe(transfer), 0, c.status)
        c.drain(transfer & has(2165), count * 300, percent=False)
        clear_pp(c, c.sample_slots(c.pp > 0, foe(transfer * has(2173) * count)))
        sleep = hit & has(2200)
        both = c.afflict(jnp.broadcast_to(sleep.any(), (2,)), 25)
        c.afflict(sleep & ~both.all(), 8)
        clean = hit & has(2482)
        c.heal(clean, (c.status > 0).sum(-1) * c.cap * 3 // 10)
        c.status = choose(clean, 0, c.status)

    @book.on(
        P.HIT,
        S.EFFECT,
        164,
        469,
        470,
        692,
        716,
        726,
        800,
        834,
        944,
        1023,
        1089,
        1162,
        1165,
        1188,
        1228,
        1348,
        1393,
        1400,
        1617,
        1622,
        1687,
        1975,
        2145,
    )
    def windows(c):
        has = c.effect
        for eid, key in (
            (164, "turn_counter"),
            (469, "turn_seal"),
            (470, "turn_fear"),
            (692, "crit_counter"),
            (716, "turn_pp_clear"),
            (800, "aegis"),
            (834, "turn_binding"),
            (944, "turn_sunder"),
            (1023, "turn_evasion"),
            (1023, "dodge"),
            (1089, "turn_rage"),
            (1162, "turn_sleep"),
            (1165, "turn_glory"),
            (1188, "turn_counter"),
            (1228, "turn_rage"),
            (1348, "turn_drag"),
            (1393, "turn_struggle"),
            (1400, "turn_pp_lock"),
            (1617, "turn_counter"),
            (1622, "turn_null"),
            (1687, "reflect"),
            (1975, "turn_dodge"),
            (1975, "dodge"),
        ):
            c.grant(key, c.hit & has(eid), c.arg(eid))
        c.grant("no_first", c.hit & has(726), 3)
        c.set("counter_kind_extra", c.hit & has(164, 1188, 1617), c.move)
        c.set("cleanse_kind", c.hit & has(1400), code(c.arg(1400, 2)))
        transfer = c.hit & has(2145) & (c.status > 0).any(-1)
        c.status = choose(foe(transfer), jnp.maximum(foe(c.status), c.status), c.status)
        c.status = choose(transfer, 0, c.status)
        c.grant("turn_mute", foe(transfer), foe(c.arg(2145)))


def register_reactions(book):
    @book.on(P.ENTER, S.EFFECT, 1600)
    def switch(c):
        c.afflict(foe(c.voluntary) & (c.get("turn_flare") > 0), 5)

    @book.on(P.POWER, S.EFFECT, 2549)
    def guard(c):
        c.cut += 70 * (c.get("turn_calm") > 0)

    @book.on(
        P.AFTER_USE,
        S.EFFECT,
        164,
        469,
        470,
        716,
        800,
        834,
        855,
        864,
        944,
        1023,
        1089,
        1162,
        1165,
        1188,
        1228,
        1348,
        1393,
        1400,
        1617,
        1793,
        1975,
        2006,
        2126,
    )
    def reactions(c):
        attack = foe(c.used & c.attack)
        support = foe(c.used & ~c.attack)
        received = foe(c.dealt)
        turn = attack & (c.get("turn_counter") > 0)
        mode = c.get("counter_kind_extra")
        src = c.rules.book
        kind = (
            src.argument(mode, 164, 2) + src.argument(mode, 1188, 1) + src.argument(mode, 1617, 2)
        )
        fail = turn & ~c.afflict(turn, code(kind))
        c.drain(fail & src.effect(mode, 1188), foe(c.cap) // 3)
        c.boost(fail & src.effect(mode, 1617), 1)
        c.afflict(support & (c.get("turn_seal") > 0), 5)
        c.afflict(c.strike & (c.get("turn_fear") > 0), 7)
        c.afflict(c.strike & (c.get("turn_frost") > 0), 14)
        c.afflict(c.cleared & (c.s.effect("turn_pp_lock") > 0), c.get("cleanse_kind"))
        clear_pp(
            c,
            c.sample_slots(c.pp > 0, foe(attack & (c.get("turn_pp_clear") > 0)).astype(jnp.int32)),
        )
        c.grant("guard_limit", support & (c.get("aegis") > 0), 3)
        lost = (c.s.stages > 0).any(-1) & ~(c.stage > 0).any(-1)
        c.grant("block_status", foe(lost & (c.get("turn_binding") > 0)), 2)
        stone = lost & (c.soul == 1690)
        failed = stone & ~c.afflict(stone, 9)
        c.clear_turns(foe(failed))
        c.guard += failed * (c.cap // 3)
        ratio = c.get("counter_ratio") + 50 * (c.get("recoil") > 0)
        c.deal(received > 0, received * ratio // 100)
        c.set("counter_ratio", received > 0, 0)
        c.heal((c.get("reverse_guard") > 0) & (received > 777), c.cap)
        c.set("reverse_guard", received > 0, 0)
        c.deal(
            attack & (c.get("turn_sunder") > 0),
            (c.stats[:, 2] + c.stats[:, 4]) * 40 // 100,
            percent=True,
        )
        c.heal(attack & ~foe(c.hit) & (c.get("turn_evasion") > 0), c.cap // 3)
        c.grant("turn_disrupt", foe(attack & (c.get("turn_glory") > 0)), 3)
        random = (attack & (c.get("turn_rage") > 0)) | (support & (c.get("turn_drag") > 0))
        c.clear_turns(foe(random & ~random_pair(c, random)))
        proc = (c.get("turn_sleep") > 0) & c.hit
        c.set("last_damage", proc & ~c.afflict(proc, 7), 300)
        strike = c.used & (c.get("turn_struggle") > 0)
        lowered = c.change(foe(strike), [0, -1, 0, 0, -1, 0])
        c.deal(strike & ~foe(lowered), foe(c.cap) // 3, percent=True)
        reactive = foe(c.strike) & (c.get("turn_dodge") > 0)
        c.afflict(reactive, jnp.where(c.chance(reactive, 50), 28, 5))
        invalid = c.used & ~c.hit
        c.grant("block_once", invalid & c.effect(2006), 1)
        c.set("surprise", invalid & c.effect(2006), 1)
        c.boost(foe(attack & (c.get("surprise") > 0) & (received == 0)), 1)
        c.set("surprise", attack, 0)
        fire = invalid & c.effect(2126)
        c.clear_turns(foe(fire))
        c.stage = choose(foe(fire), jnp.minimum(c.stage, 0), c.stage)
        c.afflict(fire, 20)


def _king_marks(c, eligible):
    """OpenSeer fx_b4.cpp give_mark, for the souls registered in this ruleset."""
    marks = (
        (2121, "thunderbolts", 6),
        (1971, "ice", 3),
        (1825, "jasmine", 3),
        (2051, "sundial", 5),
        (2150, "mirrors", 4),
        (2072, "serenity", 5),
        (2093, "fire_scar", 3),
        (1932, "tide", 8),
    )
    # Bench counters live in per-slot memory. Active counters are also updated
    # in the current context, which writes them back on the next switch.
    indices = jnp.array([c.rules.book.persistent.index(key) for _, key, _ in marks])
    soul = jnp.array([sid for sid, _, _ in marks])
    layers = jnp.array([n for _, _, n in marks])
    grant = eligible[..., None] & (c.team_builds[..., 1, None] == soul)
    memory = c.s.memory
    values = jnp.where(grant, layers, memory[..., indices])
    c.s = c.s._replace(memory=memory.at[..., indices].set(values, unique_indices=True))
    active = active_rows(eligible, c.s.active)
    for sid, key, n in marks:
        c.set(key, active & (c.soul == sid), n)


def register_special(book):
    book.fields("rune_chain", "star_bless", "path_victory")
    book.fields("kings_used", "royal_used", "dark_count", persistent=True)

    @book.on(P.HIT, S.EFFECT, 1094, 1095, 1096, 1097, 1098)
    def emperor(c):
        has = c.effect
        star = c.hit & has(1094)
        removed = c.clear_turns(foe(star))
        clear_pp(c, c.sample_slots(c.pp > 0, 2 * removed))
        strong = foe(star) & (c.stage > 0).any(-1)
        c.stage = choose(strong, jnp.minimum(c.stage, 0), c.stage)
        c.grant("turn_star", foe(strong), 3)
        gate = c.hit & has(1095)
        c.grant("charges", gate, 2)
        c.grant("turn_pp_loss", gate, 3)
        cycle = c.hit & has(1096)
        c.boost(cycle, 1 + (c.hp * 2 < c.cap))
        c.set("turn_drain", cycle, 4)
        c.set("drain_mode", cycle, c.move)
        c.afflict(c.hit & has(1097) & (c.dealt < 280), 6)
        c.grant("block_attack", foe(c.hit & has(1097) & (foe(c.hp) > 0)), 2)
        c.set("star_chance", cycle, 2)

    @book.on(P.AFTER_USE, S.EFFECT, 1094, 1095, 1096, 1097, 1098)
    def rage(c):
        has = c.effect
        c.deal(foe(c.used & c.attack) & (c.get("turn_pp_loss") > 0), foe(c.cap) // 3, percent=True)
        active = c.used & (c.soul == 622) & (foe(c.hp) > 0)
        boost = c.get("star_chance") > 0
        ok = c.chance(active, jnp.where(boost, 100, 50 + 20 * (c.get("turn_star") > 0)))
        c.set("star_chance", active & boost & ~has(1096), c.get("star_chance") - 1)
        c.deal(ok & has(1094) & ~foe((c.stage > 0).any(-1)), foe(c.cap) // 3, percent=True)
        c.grant("protected_turns", ok & has(1095), 2 + c.last)
        c.grant("priority", ok & has(1095), 3)
        c.grant("extra_amp", ok & has(1096), 3)
        c.set("star_reduction", ok & has(1096), 2)
        blind = ok & has(1097)
        landed = c.afflict(c.chance(blind, 50), 10)
        c.grant("block_status", foe(blind & ~landed), 2)
        c.set("star_priority", ok & has(1098), 2)

    @book.on(
        P.HIT,
        S.EFFECT,
        1902,
        1906,
        1973,
        2106,
        2107,
        2108,
        2117,
        2254,
        2255,
        2262,
        2263,
        2264,
        2567,
    )
    def unique(c):
        hit, has = c.hit, c.effect
        c.set("seals", hit & has(1902), jnp.minimum(6, c.get("seals") + 2))
        decree = hit & has(1906) & (c.get("royal_used") == 0)
        c.set("royal_used", decree, 1)
        c.set("seals", decree, 6)
        c.clear_turns(foe(decree))
        c.guard = jnp.where(foe(decree), 0, c.guard)
        c.barrier = jnp.where(foe(decree), 0, c.barrier)
        c.heal(decree, c.cap, skill=True)
        c.restore(decree, 100)
        c.set("edict", decree, 7)
        open_shields(c, hit & has(1973), hit & has(1973))
        birth, fall = hit & has(2106), hit & has(2107)
        a, b = c.get("birth") + birth, c.get("fall") + fall
        swap = hit & has(2108)
        c.set("birth", birth | swap, jnp.where(swap, b, a))
        c.set("fall", fall | swap, jnp.where(swap, a, b))
        gain = c.heal(birth & (a > b), c.cap, skill=True)
        c.deal(gain > 0, gain, percent=True)
        dead = c.s.present & (c.s.hp == 0) & ~c.s.vanished
        dead &= jnp.arange(c.rules.size) != c.s.active[:, None]
        vanish = fall & (b > a)
        c.s = c.s._replace(vanished=c.s.vanished | (foe(vanish)[:, None] & dead))
        elemental(c, vanish & ~foe(dead.any(-1)), 200, 224)
        c.set("power_bonus", swap & (foe(c.hp) > 0), 40 * b)
        c.set("next_surge", swap & (foe(c.hp) > 0), a)
        black = hit & has(2254)
        cost = black * (c.base // 10)
        c.change_max_hp(c.s.active, -cost)
        c.hp = jnp.minimum(c.cap, c.hp)
        c.set("black_power", black, c.get("black_power") + cost // 10)
        target = foe(hit & has(2255))
        dragon = c.rules.element_index[15]
        same = c.rules.relations[dragon, c.element, 1] > 1
        c.grant("block_next", target & same, 1)
        c.set("element_override", target & ~same, dragon + 1)
        c.grant("tide", hit & has(2262), foe(c.get("tears")))
        consume = hit & has(2263)
        drops = c.guard // 250
        c.guard = jnp.where(consume, 0, c.guard)
        c.set("tears", foe(consume), c.get("tears") + foe(drops))
        c.afflict(consume & (drops > 0), 1, 2 * drops)
        c.afflict(hit & has(2117) & (foe(c.status[:, 2]) > 0), 16, convert=True)
        wave = hit & has(2264)
        total = c.cap // 4
        true = total * jnp.minimum(8, c.get("tide")) // 8
        dealt = c.deal(wave, total - true, percent=True) + c.deal(wave, true, true=True)
        c.heal(wave, dealt * jnp.minimum(4, foe(c.get("tears"))) // 4, skill=True)
        c.grant("ice_spell", hit & has(2567), 3)

    @book.on(P.HIT, S.EFFECT, 2149, 2150, 2151, 2152, 2153, 2154, 2155)
    def engineering(c):
        first = c.hit & c.first
        bits = c.get("constructs")
        inherit = c.hit & c.effect(2153)
        for i in range(4):
            bits |= (first & c.effect(2149 + i)).astype(jnp.int32) << i
        c.set("constructs", first, bits)
        c.clear_turns(foe((first & c.effect(2149)) | (inherit & ((bits & 1) > 0))))
        c.grant("turn_attack_down", foe((first & c.effect(2150)) | (inherit & ((bits & 2) > 0))), 2)
        c.drain(c.hit & c.effect(2155) & (construct_count(c) < 2), foe(c.cap) // 3)
        partner(c, c.hit & c.effect(2154))

    @book.on(
        P.HIT, S.EFFECT, 2303, 2305, 2388, 2393, 2395, 2396, 2397, 2398, 2399, 2400, 2401, 2575
    )
    def curses(c):
        hit, has = c.hit, c.effect
        dream = hit & has(2303)
        full = c.hp == c.cap
        c.hurt(dream & full, c.cap // 3, true=True)
        c.afflict(dream & full, 8)
        c.drain(dream & ~full, foe(c.cap) // 3)
        c.pp = jnp.maximum(0, c.pp - foe(dream & ~full)[:, None])
        once = hit & has(2305) & ~(c.get("dream_used") > 0).any()
        c.set("dream_used", once, 1)
        sacrifice = once & (c.get("risk") > 0) & (c.get("hope") >= 0) & (c.get("hope") < 100)
        c.set("risk", sacrifice, c.get("risk") + 1)
        c.set("dark_count", once & (c.get("hope") < 0), 10)
        c.hp = jnp.where(sacrifice, 0, c.hp)
        rune = hit & has(2388)
        c.status = choose(rune, 0, c.status)
        c.hurt(rune, c.hp * 35 // 100, true=True)
        elemental(c, rune, c.cap // 2, 18)
        c.grant("turn_rune", hit & has(2393), 3)
        c.grant("rune_chain", hit & has(34) & (c.soul == 1016), 3)
        c.set("sundial_amp", hit & has(2396), jnp.minimum(120, c.get("sundial_amp") + 30))
        star = hit & has(2397) & (foe(c.hp) == 0)
        c.set("star_bless", star, foe(c.get("wither")))
        dusk = hit & has(2398)
        c.boost(dusk, 1)
        sick = (c.s.status > 0).any(-1)
        previous = c.get("previous_slot") - 1
        heal = dusk & sick & (previous >= 0) & (previous != c.s.active)
        slots = jnp.maximum(0, previous)
        hp = active_rows(c.s.hp, slots)
        recovered = jnp.minimum(active_rows(c.s.stats, slots)[:, 0], hp + c.cap // 3)
        c.s = c.s._replace(
            hp=replace_active(c.s.hp, slots, jnp.where(heal & (hp > 0), recovered, hp))
        )
        old = hit & has(2399) & (c.get("block_status") > 0).any()
        weak = foe(old) & (c.status[:, 14] > 0)
        c.status = c.status.at[:, 14].set(
            jnp.where(weak, 1 + foe(c.get("sundial")), c.status[:, 14])
        )
        c.set(
            "wither", foe((dusk & ~sick) | (old & ~foe(sick))), jnp.minimum(5, c.get("wither") + 1)
        )
        c.drain(hit & has(2401), c.s.vanished.sum() * foe(c.cap) // 10)
        challenge = hit & has(2575)
        path = challenge & (c.get("path_victory") > 0)
        c.set("path", foe(path), 0)
        c.set("reverse", foe(path), 0)
        c.grant("weak", foe(path), foe(c.arg(2575)))
        c.grant("stagger", foe(challenge & ~path), foe(c.arg(2575, 1)))

    @book.on(P.HIT, S.EFFECT, 2469, 2472, 2473, 2480, 2481, 2487, 2548, 2550, 2551, 2552)
    def spirits(c):
        hit, has = c.hit, c.effect
        summon = hit & has(2473) & (c.get("ghost_gain") == 0)
        c.set("ghost_gain", summon, 1)
        n = c.s.present.sum(-1) - c.alive
        spend = hit & has(2469)
        total = c.zero
        for name in ("ghost_attack", "ghost_guard", "ghost_pink", "ghost_pierce"):
            add = summon & (n > 0) & (c.get(name) == 0)
            c.grant(name, add, 2)
            n -= add
            total += c.get(name) > 0
            c.set(name, spend, 0)
        c.heal(spend, c.cap * total // 4, skill=True)
        c.restore(spend, total)
        silence = (spend & (total >= 4)).any()
        if book.openseer_extras:
            from .potion_souls import apply_guiling

            apply_guiling(c, silence, 4 + (spend & ~c.first).any())
        else:
            for key in ("skill_lock", "silence_status", "stop_healing", "turn_mute"):
                c.grant(key, silence, 4)
        burst = hit & has(2472)
        amount = jnp.maximum(4, c.get("ghost_damage"))
        applied = c.deal(burst, amount)
        bench = (c.s.active[:, None] != jnp.arange(c.rules.size)) & (c.s.hp > 0)
        resist = c.rules.resistances[c.s.team, 0]
        loss = foe(amount)[:, None] - foe(amount)[:, None] * resist // 100
        struck = foe(burst)[:, None] & bench
        c.s = c.s._replace(hp=jnp.maximum(0, c.s.hp - loss * struck))
        missed = (applied == 0).astype(jnp.int32) + foe((struck & (loss == 0)).sum(-1))
        c.set("ghost_damage", burst, jnp.minimum(c.cap, amount * (4**missed)))
        c.restore(hit & has(2480) & ~foe((c.status > 0).any(-1)), 3)
        share = hit & has(2487) & (foe(c.hp) > 0)
        avg = (c.get("fire_forge") + c.get("fire_scar")) // 2
        c.set("fire_forge", share, avg)
        c.set("fire_scar", share, avg)
        c.set("fire_kill", hit & has(2481), 1)
        pairs = jnp.minimum(c.get("fire_forge"), c.get("fire_scar"))
        c.set("inferno_next", foe(hit & (foe(c.hp) == 0) & (c.get("fire_kill") > 0)), foe(pairs))
        verdict = hit & has(2550)
        c.grant("crit", verdict & (foe(c.get("verdict")) >= 3), 3)
        c.set("verdict", foe(verdict), jnp.minimum(3, c.get("verdict") + 1))
        clear = hit & has(2548)
        both = (c.status > 0).any(-1)
        size = foe(c.stats[:, 2] + c.stats[:, 4]) * 35 // 100
        c.deal(clear & both.any(), size, true=True)
        c.drain(clear & ~foe(both), size, percent=False)
        c.status = jnp.where(clear.any(), 0, c.status)
        ko = hit & has(2551) & (foe(c.hp) == 0)
        n = c.get("thunderbolts") + 1
        c.set("thunderbolts", ko, jnp.minimum(6, n) if book.openseer else n)
        c.set("shock_next", foe(ko), 1)
        c.set("scripture", hit & has(2552) & ~ko, 1)
        shock = hit & ~c.attack & (c.get("scripture") > 0) & foe(c.get("verdict") > 0)
        c.set("scripture", shock, 0)
        c.set("verdict", foe(shock), c.get("verdict") - 1)
        elemental(c, shock, c.stats[:, 5] * 3 // 10, 80)

    @book.on(P.HIT, S.EFFECT, 2553)
    def crown(c):
        used = c.hit & c.effect(2553) & (c.get("kings_used") == 0)
        c.set("kings_used", used, 1)
        c.grant("block_next", foe(used), 1)
        bench = c.s.active[:, None] != jnp.arange(c.rules.size)
        if book.openseer:
            kings = c.rules.kings[c.s.team] & c.s.present & ~c.s.vanished & (c.s.hp > 0)
            unused = (kings & bench & ~c.s.seen).sum(-1)
            draft = c.s.draft
            if draft is not None:
                # Even an explicit zero unpicked kings overrides the no-BP fallback.
                unused = jnp.where(
                    (draft.squad >= 0).any(-1), bp.unpicked_kings(draft, c.rules.kings), unused
                )
            count = 1 + unused
            _king_marks(c, kings & (used & (count >= 5))[:, None])
            c.hp = jnp.where(used, (count > 5).astype(jnp.int32), c.hp)
        else:
            kings = jnp.isin(c.team_builds[:, :, 0], jnp.array([3740, 4004, 4125, 3507]))
            c.hp = jnp.where(used, 0, c.hp)
        recover = used[:, None] & bench & kings & (c.s.hp > 0)
        pp = c.rules.move(c.team_builds[..., 13:])[..., 5]
        c.s = c.s._replace(
            hp=jnp.where(recover, c.s.stats[..., 0], c.s.hp),
            pp=jnp.where(recover[..., None], pp, c.s.pp),
        )

    @book.on(P.ENTER, S.EFFECT, 2481)
    def inferno(c):
        count = foe(c.get("inferno_next"))
        active = foe(c.entered) & (count > 0)
        for i, kind in enumerate((17, 5, 20)):
            c.afflict(active & (count > i), kind)
        c.drain(active, foe(c.cap) * count // 10)
        c.set("inferno_next", c.entered, 0)

    @book.on(P.START, S.EFFECT, 2575)
    def paths(c):
        c.set("path_victory", c.soul == 2147, foe(c.soul == 1967))

    @book.on(P.DAMAGE, S.EFFECT, 2575)
    def victory(c):
        block = (c.get("path_victory") > 0) & foe(c.strike & (c.soul == 1967))
        c.damage = jnp.where(foe(block), 0, c.damage)
        c.set("path_victory", block, 0)

    @book.on(P.BEFORE_USE, S.EFFECT, 2395)
    def runes(c):
        c.blocked |= ~c.attack & foe(c.get("rune_chain") > 0)
        c.set("high_start", c.soul == 1016, c.hp > foe(c.hp))
        c.set("low_start", c.soul == 1016, c.hp < foe(c.hp))
        c.set("unbroken", c.soul == 1016, (c.status > 0).any(-1))

    @book.on(P.AFTER_USE, S.EFFECT, 1101, 2304, 2394)
    def invalid(c):
        fail = c.used & ~c.hit
        miss = fail & c.effect(1101) & ~c.blocked
        c.hp = jnp.where(miss, 0, c.hp)
        c.boost(foe(miss), -1)
        clear_pp(c, c.sample_slots(c.pp > 0, 3 * foe(miss)))
        shadow = fail & c.effect(2304)
        c.clear_turns(foe(shadow))
        control = jnp.array(CONTROL)
        kind = control[c.draw_int(shadow, len(CONTROL))]
        failed = shadow & ~c.afflict(shadow & (c.get("risk") > 0), kind)
        c.grant("block_status", foe(failed), 1)
        c.grant("reflect", failed, 1)
        chain = (c.get("rune_chain") > 0) & foe(c.used)
        c.deal(chain & foe(c.attack), foe(c.dealt), true=True)
        c.set("rune_chain", chain, 0)
        c.grant("rune_chain", fail & c.effect(2394), 3)

    @book.on(P.END, S.EFFECT, 1906, 2397, 2399)
    def end(c):
        n = c.get("edict")
        expire = (n == 1) | ((n > 0) & (foe(c.hp) == 0))
        c.pp = choose(expire, 0, c.pp)
        c.hp = jnp.where(expire & (c.hp > 0), 1, c.hp)
        c.grant("skill_lock", expire, 2)
        c.set("edict", n > 0, jnp.where(expire, 0, n - 1))
        c.set("rune_chain", c.get("rune_chain") > 0, c.get("rune_chain") - 1)
        c.status += (c.get("wither") > 0)[:, None] & (c.status > 0)
        c.restore(c.get("star_bless") > 0, 2)
        c.heal(c.get("star_bless") > 1, c.cap // 4)
