"""Soul mechanics for additional 6v6 opponents, executed by the shared phase scheduler."""

import jax.numpy as jnp

from ..engine.context import choose, foe
from ..engine.program import Phase as P
from ..engine.program import Source as S
from .equipment import INSTANT_KO
from .marks import clear_pp

# Fire, electric, steel, dragon, ancient, demon, light/dark, saint/electric,
# electric/steel, samsara and void. Some are used only by secondary attacks.
EXTRA_ELEMENTS = (3, 5, 6, 15, 18, 19, 69, 80, 122, 224, 226)


def matchup(c):
    return c.rules.relations[c.element, foe(c.element), 0]


def elemental(c, mask, amount, *types):
    indices = jnp.array([c.rules.element_index[t] for t in types])
    best = c.rules.relations[indices[:, None], foe(c.element), 0].max(0)
    c.deal(mask, (amount * best).astype(jnp.int32), true=True)


def construct_count(c):
    return ((c.get("constructs")[:, None] & jnp.array([1, 2, 4, 8])) != 0).sum(-1)


def partner(c, mask):
    attack = construct_count(c) >= 2
    elemental(c, mask & attack, 300, 5, 6, 122)
    c.afflict(mask & ~attack, 5)
    c.guard += 300 * (mask & ~attack)


def open_shields(c, shield, barrier):
    c.guard += 300 * (shield & (c.get("royal_shield") == 0))
    c.barrier += 300 * (barrier & (c.get("royal_barrier") == 0))
    c.set("royal_shield", shield, 1)
    c.set("status_guard", shield, 28)
    c.set("royal_barrier", barrier, 1)


def ice_exit(c, mask):
    removed = c.clear_turns(foe(mask))
    c.afflict(mask, 16)
    c.set("next_ice_spell", mask & ~foe(removed), 3)


def judgement(c, mask):
    target = foe(mask)
    c.guard = jnp.where(target, 0, c.guard + mask * foe(c.guard))
    c.barrier = jnp.where(target, 0, c.barrier + mask * foe(c.barrier))
    raised = target & (c.stage > 0).any(-1)
    changed = c.change(raised, [0, -2, 0, -2, 0, 0])
    c.stage = choose(raised & ~changed, jnp.minimum(0, c.stage), c.stage)
    c.grant("silence_damage", raised & ~changed, 1)


def forgive(c, mask):
    c.heal(mask, c.cap * (1 + (c.status > 0).any(-1)) // 3)
    c.status = c.status.at[:, 6:8].set(choose(mask, 0, c.status[:, 6:8]))


def register(book):
    book.fields(
        "dragon_hp",
        "seals",
        "constructs",
        "courage",
        "tears",
        "ice_spell",
        "birth",
        "fall",
        "curse_count",
        "royal_shield",
        "royal_barrier",
        "blood_cut",
        "blood_pact",
        "element_override",
        "status_guard",
        "guard_caps_extra",
        "halve_fixed",
        "silent_start",
        "dragon_calm",
        "low_start",
        "high_start",
        "stunned_start",
        "last_kind",
        "thunder_attack",
        "thunder_status",
        "judged",
        "forgiven",
        "reflect_once",
        "fury_attack",
        "challenge",
        "bonus_level",
        "next_surge",
        "power_bonus",
        "recorded",
        "record_valid",
        "drone_cooldown",
        "drone_wait",
        "counter_hit",
        "black_power",
        "copy_immunity",
        "half_extra_once",
        "power_strike",
        "wither",
    )
    book.fields("tide", "sundial", persistent=book.openseer)
    book.fields(
        "unbroken",
        "black_hole",
        "resolve",
        "sea_revive",
        "thunderbolts",
        "verdict",
        "fire_scar",
        "fire_forge",
        "light_reverse",
        "sundial_amp",
        persistent=True,
    )
    book.fields(
        "next_blood",
        "next_blood_guard",
        "next_ice_spell",
        "royal_amp",
        "royal_pink",
        "royal_suppress",
        "hope",
        "risk",
        "drone_count",
        team=True,
    )
    book.fields(
        "prevent_up",
        "stop_healing",
        "sea_mark",
        "war_cut",
        "war_heal",
        "ghost_attack",
        "ghost_guard",
        "ghost_pink",
        "ghost_pierce",
        timed=True,
    )
    if book.openseer_extras:
        book.public.update(("stop_healing", "royal_suppress"))
    register_entry(book)
    register_start(book)
    register_action(book)
    register_end(book)


def register_entry(book):
    if book.openseer:

        @book.on(P.LEAVE, S.SOUL, 1932, 2121)
        def keep_full_marks(c, _):
            # Both marks earned via 2553 start at their retention threshold.
            c.set("tide", c.leaving & (c.soul == 1932) & (c.get("tide") < 8), 0)
            c.set("thunderbolts", c.leaving & (c.soul == 2121) & (c.get("thunderbolts") < 6), 0)

    @book.on(P.OPEN, S.SOUL, 2117, 1723, 622, 1972, 2139)
    def opening(c, _):
        soul = c.team_builds[:, :, 1]
        x = c.s.stats
        c.set("drone_count", c.has(2139), 5)
        x += (soul == 2139)[..., None] * 40
        cost = (soul == 2117) * (x[..., 0] // 5)
        x += cost[..., None] * jnp.array([-1, 1, 1, 1, 1, 1])
        both = jnp.minimum(x[..., 1], x[..., 3])
        for column in (2, 4):
            x = x.at[..., column].set(jnp.where(soul == 1723, both, x[..., column]))
        c.set_opening_stats(x)
        c.grant("immune", c.has(622), 3)
        c.grant("immune_down", c.has(622), 3)
        instant = c.s.present & (c.team_builds[..., 3] == INSTANT_KO)
        c.set("risk", c.has(1972), 1 + foe(instant.sum(-1)))

    @book.on(P.LEAVE, S.SOUL, 1357, 2051)
    def contract(c, _):
        leave = (c.soul == 1357) & c.leaving
        c.set("next_blood", leave, c.stats[:, 5] * 7 // 10)
        c.set("next_blood_guard", leave & ~c.voluntary, 1)

    @book.on(P.ENTER, S.SOUL, 847, 1932, 1357, 1805, 728, 1638, 2121, 2085, 2139)
    def entry(c, _):
        sid = c.soul
        first = c.entered & (c.get("entries") == 1)
        demon = first & (sid == 847)
        c.grant("block_once", demon, 1)
        purged = c.clear_turns(foe(demon))
        c.afflict(foe(purged), 7)
        c.guard += 400 * (c.entered & (sid == 1932))
        pact = c.entered & (c.get("next_blood") > 0)
        c.set("blood_pact", pact, c.get("next_blood"))
        c.grant("immune", pact, 1)
        shield = c.entered & (((sid == 1357) & c.voluntary) | (c.get("next_blood_guard") > 0))
        c.set("blood_cut", shield, 25 + c.draw_int(shield, 26))
        c.set("next_blood", c.entered, 0)
        c.set("next_blood_guard", c.entered, 0)
        for name in ("birth", "fall"):
            c.set(name, c.entered & (sid == 1805), 2)
        target = foe(c.entered & (sid == 728)) & (c.stage > 0).any(-1)
        c.stage = choose(target, jnp.minimum(0, c.stage), c.stage)
        c.grant("prevent_up", target, 2)
        c.set("blocked_status_once", target, 1)
        c.grant("immune", c.entered & (sid == 1638), 1)
        thunder = c.entered & (sid == 2121)
        n = c.get("thunderbolts") + 1
        if book.openseer:
            n = jnp.minimum(6, n)
        c.set("thunderbolts", thunder, n)
        c.set("verdict", foe(thunder), jnp.minimum(3, c.get("verdict") + foe(n)))
        for name in ("thunder_attack", "thunder_status"):
            c.set(name, thunder, n)
        ghost = c.entered & (sid == 2085)
        affected = foe((c.status > 0).any(-1))
        c.afflict(ghost & affected, 21, 4, convert=True)
        count = c.pp[:, 4] - foe(c.pp[:, 4])
        for j, key in enumerate(("ghost_attack", "ghost_guard", "ghost_pink", "ghost_pierce")):
            c.grant(key, ghost & ~affected & (count > j), 2)

    @book.on(P.ENTER, S.SOUL, 2117, 1678, 1690, 1972, 1848, 2141, 622, 1723)
    def entrance(c, _):
        sid = c.soul
        target = c.entered & (sid == 2117) & (foe(c.cap) < c.base)
        loss = foe(target) * (c.base // 5)
        c.change_max_hp(c.s.active, loss)
        other = jnp.maximum(1, c.stats[:, 1:] - loss[:, None])
        c.stats = c.stats.at[:, 1:].set(other)
        stats = c.s.stats.at[jnp.arange(2), c.s.active].set(c.stats)
        c.s = c.s._replace(stats=stats)
        emperor = c.entered & (sid == 1678)
        c.set("status_guard", emperor, 28)
        c.afflict(emperor & (c.get("entries") == 1), 28)
        c.set("seals", emperor, 2 + 2 * foe(c.voluntary))
        c.change(c.entered & (sid == 1690), [0, 1, 0, 1, 0, 0])
        c.grant("reflect", c.entered & (sid == 1972), 1)
        c.grant("sea_mark", foe(c.entered & (sid == 1848) & (matchup(c) > 1)), 3)
        c.set("ice_spell", c.entered, c.get("next_ice_spell"))
        c.set("next_ice_spell", c.entered, 0)
        c.grant("immune_extra", c.entered & (sid == 622), 1)
        c.grant("immune_down", c.entered & (sid == 622), 1)
        if not book.openseer_extras:
            c.grant("less_heal", foe(c.entered & (sid == 1723)), 1)


def register_start(book):
    @book.on(P.START, S.SOUL, 847, 928, 1932, 1357, 1914, 1016, 2147, 728, 1638, 2051)
    def opening_checks(c, _):
        sid = c.soul
        low, high = 2 * c.hp < c.cap, 2 * c.hp > c.cap
        status = (c.status > 0).any(-1)
        up = (c.stage > 0).any(-1)
        c.set("low_start", sid == 847, low)
        c.grant("protected_turns", (sid == 847) & high, 1)
        c.priority += (sid == 847) & low
        earth = sid == 928
        c.change(earth, [0, 1, 0, 1, 1, 0])
        c.change(foe(earth), [0, -1, 0, -1, -1, 0])
        c.priority += (sid == 1932) & (c.guard > 0)
        c.set("guard_caps_extra", sid == 1932, c.guard > 0)
        c.set("stunned_start", sid == 1357, foe(c.status[:, 5]) > 0)
        c.priority += 2 * ((c.get("blood_pact") > 0) & (c.get("age") <= 3) & c.attack)
        dragon = sid == 1914
        calm = dragon & (c.hp <= c.get("dragon_hp"))
        c.grant("immune", calm, 1)
        c.set("dragon_calm", dragon, calm)
        c.set("dragon_hp", dragon, c.hp)
        ancient = sid == 1016
        c.set("unbroken", ancient, status)
        c.set("low_start", ancient, c.hp < foe(c.hp))
        c.set("high_start", ancient, c.hp > foe(c.hp))
        war = sid == 2147
        c.grant("war_cut", war & status, 2)
        c.grant("war_heal", war & ~status, 2)
        c.priority += 2 * (war & c.attack & (c.get("fury_attack") > 0))
        c.set("fury_attack", war, 0)
        chaos = sid == 728
        c.stage = choose(foe(chaos), jnp.minimum(c.stage, foe(c.stage)), c.stage)
        block = c.chance(chaos & ~up, 50)
        c.grant("block_once", block, 1)
        c.grant("turn_shield", chaos & ~up & ~block, 1)
        c.priority += 2 * ((sid == 1638) & (status | (c.stage != 0).any(-1)))
        past = sid == 2051
        same = past & (c.get("last_kind") == jnp.where(c.attack, 1, 2))
        c.priority += same
        c.set("high_start", past, same)
        c.set("silent_start", past, ~status.any())
        c.guard += (past & status.any()) * (c.cap // 3)
        c.set("wither", foe(past & status.any()), c.get("wither") + 1)

    @book.on(
        P.START,
        S.SOUL,
        2139,
        1845,
        1678,
        1919,
        1953,
        622,
        2141,
        2093,
        1829,
        1972,
        1718,
        1723,
        1579,
        1839,
    )
    def coverage(c, _):
        sid = c.soul
        rel = matchup(c)
        status = (c.status > 0).any(-1)
        up = (c.stage > 0).any(-1)
        # After 环·源 faints, the surviving drones protect its replacement.
        inherited = ((c.team_builds[..., 1] == 2139) & (c.s.hp == 0)).any(-1)
        drones = ((sid == 2139) | inherited) & (c.get("drone_count") > 1)
        copied = drones & foe((c.get("block_once") > 0) | (c.get("immune_extra") > 0))
        c.set("copy_immunity", ~c.off, copied)
        c.grant("block_once", copied & foe(c.get("block_once") > 0), 1)
        c.grant("immune_extra", copied & foe(c.get("immune_extra") > 0), 1)
        c.priority += (sid == 1845) & (construct_count(c) >= 2) & c.attack
        n = c.get("seals")
        c.grant("immune", (sid == 1678) & (n >= 4), 1)
        hole = sid == 1919
        collapse = (c.get("black_hole") > 0) | (2 * c.cap >= c.s.stats[:, :, 0].sum(-1))
        c.set("black_hole", hole, collapse)
        delta = jnp.where(collapse, -(c.base // 10), c.base // 100)
        c.change_max_hp(c.s.active, jnp.where(hole, delta, 0))
        c.hp = jnp.minimum(c.hp, c.cap)
        aligned = (sid == 1953) & (((rel > 1) & (foe(rel) > 1)) | ((rel < 1) & (foe(rel) < 1)))
        c.grant("immune", aligned, 1)
        c.grant("immune_down", aligned | (sid == 622), 1)
        c.grant("immune_extra", sid == 622, 1)
        ice = sid == 2141
        c.set("halve_fixed", ice, 1)
        c.set("high_start", ice, foe(up))
        c.grant("ice_spell", ice & foe(up), 3)
        fire = sid == 2093
        c.set("high_start", fire, c.hp > foe(c.hp))
        c.priority += fire & (c.hp > foe(c.hp)) & c.attack
        sword = sid == 1829
        c.afflict(sword, 3)
        if not book.openseer_extras:
            c.grant("stop_healing", foe(sword) & (c.status[:, 3] > 0), 1)
        c.grant("resist_extra", sword, 4 * c.get("resolve"))
        c.grant("immune", sword & (c.get("resolve") >= 10), 1)
        dream = (sid == 1972) & (rel > 1)
        c.restore(dream, 1)
        c.priority += dream
        c.priority += (sid == 1718) & (foe(c.status[:, 16]) == 0)
        if not book.openseer_extras:
            c.grant("less_heal", foe(sid == 1723), 1)
            c.grant("stop_healing", foe(c.get("royal_suppress") > 0), 1)
        c.priority += 2 * ((sid == 1579) & (c.hp * 2 < c.cap))
        c.set("judged", sid == 1579, 0)
        c.set("forgiven", sid == 1579, 0)
        decay = sid == 1839
        c.set("silent_start", decay, ~foe(status))
        c.priority += decay & ~foe(status)
        healthy = decay & ~foe((c.stage < 0).any(-1))
        c.set("high_start", decay, healthy)
        c.change(foe(healthy), [0, 0, 0, 0, -3, 0])
        c.set("power_strike", decay, jnp.where(c.kit[:, :, 2] != 4, c.kit[:, :, 3], 0).sum(-1))

    @book.on(P.PRIORITY, S.SOUL, 1678)
    def edict(c, m):
        c.priority = jnp.where(
            foe(m & (c.get("seals") >= 5)), jnp.minimum(c.priority, foe(c.priority)), c.priority
        )


def register_action(book):
    @book.on(
        P.BEFORE_USE, S.SOUL, 1914, 1016, 1805, 1638, 2121, 2139, 1919, 1953, 2093, 1723, 1579, 1848
    )
    def before(c, _):
        sid = c.soul
        incoming = foe(c.used & c.attack)
        support = c.used & ~c.attack
        c.blocked |= support & (c.get("sea_mark") > 0)
        curse = support & (sid == 1914)
        odd = (c.get("curse_count") % 2) == 0
        c.set("curse_count", curse, c.get("curse_count") + 1)
        c.clear_turns(foe(curse & odd))
        c.stage = choose(foe(curse & ~odd), jnp.minimum(0, c.stage), c.stage)
        ancient = c.used & (sid == 1016) & (c.get("high_start") > 0)
        c.deal(ancient, foe(c.cap - c.hp) * (20 + c.draw_int(ancient, 21)) // 100, percent=True)
        nest = incoming & (sid == 1805) & (foe(c.power) <= 40 * c.get("birth"))
        c.set("birth", nest, jnp.maximum(0, c.get("birth") - 1))
        slept = c.afflict(nest, 8)
        c.blocked |= foe(nest & ~slept)
        c.muted |= foe((sid == 1638) & (c.get("age") == 1)) & c.attack
        lightning = sid == 2121
        convert = lightning & incoming & (c.get("thunder_attack") > 0)
        turns = foe(c.status.max(-1))
        c.afflict(convert & (turns > 0), 5, turns * 3, convert=True)
        c.set("thunder_attack", convert, c.get("thunder_attack") - 1)
        stun = lightning & foe(support) & (c.get("thunder_status") > 0)
        c.afflict(stun, 5, 1)
        c.set("thunder_status", stun, c.get("thunder_status") - 1)
        c.sure |= (sid == 2139) & c.attack & (c.get("drone_count") > 0)
        c.blocked |= foe((sid == 1919) & (c.get("black_hole") == 0)) & c.attack
        weapon = (sid == 1953) & foe(c.used)
        lowered = foe(c.change(foe(weapon), [0, -1, 0, 0, -1, 0]))
        c.grant("next_priority", lowered, 1)
        c.grant("next_amp", lowered, 100)
        c.grant("dodge", weapon & ~lowered, 1)
        c.set("counter_hit", weapon, ~lowered)
        front = (sid == 1723) & (c.get("age") == 1)
        open_shields(c, front & incoming, front & foe(support))
        angel = incoming & (sid == 1579) & ~(c.stage > 0).any(-1)
        c.grant("dodge", angel, 1)
        judgement(c, angel)
        c.set("judged", angel, 1)
        c.hit &= (c.hp > 0).all()

    @book.on(
        P.POWER,
        S.SOUL,
        1932,
        1016,
        2147,
        2051,
        2085,
        1845,
        1678,
        1953,
        2141,
        1829,
        1972,
        1723,
        1579,
        1848,
        1839,
        1919,
    )
    def power(c, _):
        sid = c.soul
        c.skip_cost |= (sid == 1932) & (c.guard == 0)
        c.cut += c.get("blood_cut") * (c.get("age") == 1)
        c.generic_amp += 50 * ((sid == 1016) & (c.get("high_start") > 0))
        c.cut += 50 * ((sid == 1016) & (c.get("low_start") > 0))
        war = sid == 2147
        c.ignore |= war
        c.cut += 50 * (c.get("war_cut") > 0)
        c.generic_amp += 100 * (war & (c.get("record_valid") > 0) & (c.get("recorded") < 200))
        c.generic_amp += 50 * ((sid == 2051) & (c.get("high_start") > 0))
        c.extra += c.get("sundial_amp") + c.get("black_power")
        c.extra += 100 * (c.get("ghost_attack") > 0)
        c.ignore_cap |= c.get("ghost_pierce") > 0
        n = construct_count(c)
        pilot = sid == 1845
        c.cut += 10 * (4 - n) * (pilot & (n < 2))
        c.generic_amp += 15 * n * (pilot & (n >= 2))
        c.generic_amp += 11 * c.get("seals")
        resistance = foe(matchup(c))
        weak = (sid == 1953) & (resistance < 1) & (resistance > 0)
        c.extra = jnp.where(weak, c.extra / jnp.maximum(resistance, 0.125), c.extra).astype(
            jnp.int32
        )
        ice = sid == 2141
        invert = c.get("high_start") > 0
        c.cut += 50 * ice
        c.def_stage = jnp.where(ice & invert, -jnp.abs(c.def_stage), c.def_stage)
        c.atk_stage = jnp.where(ice & ~invert, jnp.maximum(0, c.atk_stage), c.atk_stage)
        c.generic_amp += 50 * (ice & ~invert)
        spell = c.get("ice_spell") > 0
        c.guaranteed |= spell | (sid == 1848)
        c.cut = jnp.where(foe(spell), jnp.maximum(0, c.cut - 20), c.cut)
        c.generic_amp += 5 * c.get("resolve")
        c.cut += 50 * ((sid == 1972) & (resistance > 1))
        layers = c.get("dark_count")
        c.cut += 5 * layers
        c.generic_amp += 5 * layers
        boosted = c.chance(c.strike & (layers > 0), 3 * layers)
        c.minimum = jnp.where(boosted, jnp.maximum(c.minimum, foe(c.cap)), c.minimum)
        c.reduce += 25 * (c.get("hope") >= 100)
        c.instakill &= foe(c.get("hope") < 100)
        c.generic_amp += 50 * (c.get("royal_shield") > 0) + 100 * (c.get("royal_amp") > 0)
        low = foe(c.strike) & (sid == 1579) & (c.hp * 2 < c.cap)
        forgive(c, low)
        c.set("forgiven", low, 1)
        cap = (sid == 1839) & (c.get("high_start") > 0)
        c.max_damage = jnp.where(cap, c.get("power_strike"), c.max_damage)
        c.power += c.get("power_bonus")
        c.set("power_bonus", c.strike, 0)
        bypass = foe((c.get("verdict") > 0) & (c.get("block_once") > 0)) & c.strike
        c.bypass |= bypass
        c.set("verdict", foe(bypass), c.get("verdict") - 1)

    @book.on(P.DAMAGE, S.SOUL, 2085)
    def blocked(c, _):
        c.damage = jnp.where(foe(c.get("ghost_guard") > 0), 0, c.damage)

    @book.on(P.RECEIVED, S.SOUL, 928, 1919, 1848, 2085, 1972)
    def receive(c, _):
        sid = c.soul
        loss = foe(c.dealt)
        hit = loss > 0
        flower = (c.get("risk") > 0) & (c.get("hope") >= 0) & (c.get("hope") < 100)
        destroyed = flower & foe(c.instakill) & (c.hp == 0) & hit
        c.set("hope", destroyed, -1)
        clear_pp(c, foe(destroyed)[:, None])
        earth = (sid == 928) & hit
        c.heal(earth & (loss > 350), c.cap)
        c.deal(earth & (loss < 350), loss // 2, percent=True)
        c.set("black_hole", (sid == 1919) & hit, 1)
        c.hurt(c.get("sea_mark") > 0, loss // 2, percent=True)
        ghost = (sid == 2085) & foe(c.used & c.attack)
        c.grant("ghost_attack", ghost & (loss < 300), 2)
        c.grant("ghost_guard", ghost & (loss > 200), 2)

    @book.on(P.HIT, S.SOUL, 1638, 1357, 1914, 2147)
    def on_hit(c, _):
        sid = c.soul
        warrior = c.hit & (sid == 1638)
        count = jnp.where(c.get("challenge") > 0, 6, 3)
        roll = c.draw_int(warrior, 6)
        selected = ((jnp.arange(6) + roll[:, None]) % 6 < count[:, None]).astype(jnp.int32)
        lowered = foe(c.change(foe(warrior), -foe(selected)))
        c.change(lowered, selected)
        c.set("bonus_level", warrior, ~lowered)
        down = (c.stage < 0).sum(-1)
        c.set("courage", warrior & (c.stage > 0).any(-1), jnp.minimum(7, c.get("courage") + 1))
        c.deal(warrior, down * 30, true=True)
        c.set("challenge", warrior, down > 0)
        c.drain(warrior & (c.status > 0).any(-1), foe(c.cap) // 4)
        c.deal(
            c.strike & (sid == 1357) & (c.get("stunned_start") > 0), foe(c.cap) // 3, percent=True
        )
        spell = c.hit & ~c.attack & (sid == 1914)
        elemental(c, spell & (c.get("curse_count") % 2 == 1), 250, 15)
        elemental(c, spell & (c.get("curse_count") % 2 == 0), 250, 19)

    @book.on(P.AFTER_USE, S.SOUL, 1932, 1357, 2147, 1805, 728, 2051, 2085, 2139, 1845)
    def actions(c, _):
        sid = c.soul
        attack = c.used & c.attack
        water = attack & (sid == 1932)
        tide = c.get("tide") + 1
        c.set("tide", water & (c.guard > 0), jnp.minimum(8, tide) if book.openseer else tide)
        c.set("tears", foe(water & (c.guard == 0)), c.get("tears") + 1)
        pact = c.used & (c.get("blood_pact") > 0) & (c.get("age") <= 3)
        c.deal(pact & c.attack, c.get("blood_pact"), percent=True)
        c.heal(pact & ~c.attack, c.get("blood_pact"), skill=True)
        clear_pp(c, c.sample_slots(c.pp > 0, foe(pact & ~c.attack).astype(jnp.int32)))
        war = attack & (sid == 2147)
        c.deal(war, c.get("recorded") // 2, percent=True)
        c.set("fury_attack", war & ~foe((c.stage > 0).any(-1)), 1)
        nest = c.used & (sid == 1805)
        sleep = nest & c.attack & (c.power <= 40 * c.get("fall"))
        c.set("fall", sleep, jnp.maximum(0, c.get("fall") - 1))
        c.deal(sleep & ~c.afflict(sleep, 8), foe(c.cap) // 3, percent=True)
        live = nest & (foe(c.hp) > 0)
        c.heal(live & (c.get("birth") >= c.get("fall")), c.cap // 4)
        c.restore(live & (c.get("fall") >= c.get("birth")), 1)
        c.grant("charges", live & (c.get("fall") == c.get("birth")), 1)
        c.stage = choose(foe(sid == 728), jnp.minimum(c.stage, foe(c.stage)), c.stage)
        old = c.used & (sid == 2051)
        diff = old & (c.get("last_kind") > 0) & (c.get("high_start") == 0)
        c.deal(diff, c.heal(diff, c.cap // 3), percent=True)
        n = c.get("sundial") + 1
        c.set("sundial", old & (c.get("last_kind") == 0), jnp.minimum(5, n) if book.openseer else n)
        active = old & (c.get("last_kind") > 0)
        kinds = jnp.array([1, 2, 3, 4, 10, 11, 12, 14, 15, 18])
        landed = c.afflict(active, kinds[c.draw_int(active, len(kinds))])
        c.drain(active & ~landed, foe(c.cap) // 3)
        c.set("last_kind", old, jnp.where(c.attack, 1, 2))
        c.set("last_kind", old & c.effect(2400) & (foe(c.hp) > 0), 0)
        ghost = attack & (sid == 2085)
        c.grant("ghost_pink", ghost & (c.dealt < 300), 2)
        c.grant("ghost_pierce", ghost & (c.dealt > 200), 2)
        ring = attack & (sid == 2139)
        c.deal(ring, c.dealt * 40 // 100, true=True)
        c.heal(ring, c.dealt * 80 // 100)
        c.grant("block_attack", foe(ring & (c.dealt > 300)), 2)
        c.grant("block_status", foe(ring & (c.dealt <= 300)), 2)
        partner(c, (sid == 1845) & c.acting & c.selected & ~c.used)

    @book.on(P.AFTER_USE, S.SOUL, 1678, 1690, 622, 2093, 1718, 1848, 1839)
    def counters(c, _):
        sid = c.soul
        attack = c.used & c.attack
        n = c.get("seals")
        c.deal(attack & (n >= 2), n * 37)
        stone = attack & (sid == 1690)
        shield = stone & (c.guard > 0)
        c.drain(shield, c.guard * 70 // 100)
        ok = c.afflict(c.chance(shield, 70), 9)
        c.boost(shield & ~ok, 1)
        c.deal(stone, jnp.maximum(c.stage, 0).sum(-1) * 30)
        c.heal(c.acting & c.has(622), c.cap // 8)
        high = attack & (sid == 2093) & (c.get("high_start") > 0)
        c.status = c.status.at[:, 36].set(jnp.where(high, 3, c.status[:, 36]))
        scar = c.get("fire_scar") + 1
        c.set("fire_scar", high, jnp.minimum(3, scar) if book.openseer else scar)
        moon = c.used & (sid == 1718)
        frozen = c.afflict(c.chance(moon, 50), 16)
        c.clear_turns(foe(moon & ~frozen))
        ice = moon & c.attack
        has_ice = foe(c.status[:, 16]) > 0
        c.deal(ice & has_ice, foe(c.cap) // 3, percent=True)
        c.drain(ice & ~has_ice, foe(c.cap) // 3)
        c.grant("sea_mark", foe(attack & (sid == 1848)), 3)
        decay = sid == 1839
        c.drain(decay & c.used & (c.get("silent_start") > 0), c.get("power_strike"), percent=False)
        incoming = decay & foe(c.used)
        weak, sick = (c.stage < 0).any(-1), (c.status > 0).any(-1)
        parasitic = c.afflict(incoming & weak, 12)
        bleed = c.afflict(incoming & sick, 4)
        c.heal(incoming & weak & ~parasitic, 200 * (1 + sick))
        c.status = choose(
            incoming & sick & ~bleed,
            jnp.where(c.status > 0, jnp.maximum(1, c.status - (1 + weak)[:, None]), 0),
            c.status,
        )


def register_end(book):
    @book.on(P.LETHAL, S.SOUL, 1016, 1848, 2141, 1723)
    def survival(c, _):
        sid = c.soul
        fatal = c.lethal & (c.hp == 0)
        if not book.openseer_extras:
            fatal &= c.s.hp[jnp.arange(2), c.s.active] > 0
        endure = fatal & (sid == 1016) & (c.get("unbroken") > 0)
        c.hp = jnp.where(endure, 1, c.hp)
        c.status = choose(endure, 0, c.status)
        c.set("unbroken", endure, 0)
        revive = fatal & (sid == 1848) & (c.get("sea_revive") == 0)
        c.set("sea_revive", revive, 1)
        c.clear_turns(foe(revive))
        c.stage = choose(foe(revive), jnp.minimum(0, c.stage), c.stage)
        c.hp = jnp.where(revive, c.cap, c.hp)
        c.restore(revive, 100)
        c.guard += c.cap * revive
        c.barrier += c.cap * revive
        ice_exit(c, fatal & (sid == 2141))
        royal = fatal & (sid == 1723)
        shield, barrier = c.get("royal_shield") > 0, c.get("royal_barrier") > 0
        c.set("royal_amp", royal & shield, 3)
        c.set("royal_pink", royal & barrier, 3)
        c.set("royal_suppress", royal & shield & barrier, 3)

    @book.on(P.END, S.SOUL, 847, 1932, 1357, 1914, 1016, 2147, 728, 1638, 2051, 2121, 2139, 1845)
    def recovery(c, _):
        sid = c.soul
        c.heal((sid == 847) & (c.get("low_start") > 0), c.cap // 3)
        water = sid == 1932
        c.grant("block_once", water & (c.received > 0), 1)
        heal = water & (c.received == 0)
        c.deal(heal, c.heal(heal, c.cap // 4), percent=True)
        c.grant("lock_down", foe(water & (c.get("tide") > 0)) & (c.get("tears") > 0), 3)
        c.grant("next_priority", (sid == 1357) & (foe(c.status[:, 5]) == 0), 1)
        c.heal((sid == 1914) & (c.get("dragon_calm") > 0), c.cap // 3)
        restore = (sid == 1016) & (c.get("low_start") > 0)
        c.heal(restore, 200 + c.draw_int(restore, 201))
        c.heal(c.get("war_heal") > 0, c.cap * 30 // 100)
        war = sid == 2147
        action = (c.used & c.attack).any()
        c.set("recorded", war, jnp.where(action, c.dealt.sum(), 0))
        c.set("record_valid", war, action)
        chaos = (sid == 728) & (c.stage > 0).any(-1)
        c.deal(chaos, c.heal(chaos, c.cap // 3), percent=True)
        c.stage = choose((sid == 1638) & (c.get("bonus_level") > 0), jnp.abs(c.stage), c.stage)
        c.set("bonus_level", sid == 1638, 0)
        past = sid == 2051
        c.heal(past & (c.get("silent_start") > 0), c.guard.sum())
        weak = past & (c.get("sundial") == 0)
        failed = weak & ~c.afflict(weak, 14, 2)
        c.set("wither", foe(failed), c.get("wither") + 3)
        lightning = sid == 2121
        c.grant("next_amp", lightning & (c.hp * 2 > c.cap), 50)
        attempt = lightning & (c.hp * 2 < c.cap)
        stun = c.afflict(attempt, 5)
        clear = lightning & ((attempt & ~stun) | (c.status[:, 5] > 0))
        c.status = choose(clear, 0, c.status)
        c.clear_turns(foe(clear))
        c.stage = choose(foe(clear), jnp.minimum(c.stage, 0), c.stage)
        c.grant("no_priority", foe(lightning) & ~c.used, 2)
        ring = sid == 2139
        incoming = ring & foe(c.used & c.attack)
        small = incoming & (c.received <= 300)
        c.pp = choose(small, jnp.minimum(c.maximum, c.pp + c.maximum * 2 // 5), c.pp)
        c.set("next_priority", foe(incoming & ~small), c.get("next_priority") - 1)
        replenish = ring & ~c.used.all() & (c.get("drone_wait") == 0)
        n = jnp.minimum(4, c.get("drone_cooldown") + 1)
        c.set("drone_cooldown", replenish, n)
        c.set("drone_wait", ring, jnp.where(replenish, n, jnp.maximum(0, c.get("drone_wait") - 1)))
        drones = c.get("drone_count")
        remaining = jnp.minimum(5, drones - c.get("copy_immunity") + replenish)
        c.set("drone_count", ~c.off, remaining)
        bonus = ring * (remaining - drones) * 8
        stats = c.s.stats.at[jnp.arange(2), c.s.active].add(bonus[:, None])
        c.s = c.s._replace(stats=stats)
        c.stats += bonus[:, None]
        c.base += bonus
        c.cap += bonus
        c.hp = jnp.minimum(c.hp, c.cap)
        defend = (sid == 1845) & (construct_count(c) < 2)
        c.pp = jnp.minimum(c.maximum, c.pp + (defend[:, None] & (c.kit[:, :, 2] != 4)))

    @book.on(P.END, S.SOUL, 2117, 1678, 1690, 1953, 2093, 1829, 1972, 1723, 1579)
    def finish(c, _):
        sid = c.soul
        dragon = (sid == 2117) & (c.hp > 0)
        first = c.status[jnp.arange(2), c.primary] > 0
        second = c.status[jnp.arange(2), c.secondary] > 0
        c.restore(dragon & first, 100)
        c.grant("block_status", foe(dragon & second), 2)
        c.grant("block_attack", foe(dragon & ~first & ~second & (c.status > 0).any(-1)), 2)
        count = jnp.minimum(3, c.get("light_reverse") + (c.status > 0).any(-1))
        c.set("light_reverse", dragon, count)
        amount = c.cap * (1 + count) // 4
        overflow = jnp.maximum(0, amount - (c.cap - c.hp))
        c.heal(dragon, amount)
        c.cap = jnp.where(dragon, jnp.minimum(2 * c.base, c.cap + overflow), c.cap)
        emperor = sid == 1678
        seals = c.get("seals")
        c.heal(emperor & (seals >= 3), 221)
        c.pp = choose(emperor & (seals >= 3), jnp.maximum(1, c.pp), c.pp)
        c.grant("skill_lock", foe(emperor & (seals >= 6)), 2)
        delta = jnp.where(foe(c.used), -1, 1)
        c.set("seals", emperor & (c.get("edict") == 0), jnp.clip(seals + delta, 0, 6))
        c.status = choose((sid == 1690) & ~(c.stage > 0).any(-1), 0, c.status)
        weapon = (sid == 1953) & (matchup(c) > 1)
        c.heal(weapon, c.cap // 3)
        transfer = weapon[:, None] & (foe(c.pp) > 0)
        c.pp = jnp.minimum(c.maximum, c.pp + transfer) - foe(transfer)
        cleared = c.clear_turns(foe((sid == 1953) & (c.get("counter_hit") > 0)))
        c.status = choose(foe(cleared), 0, c.status)
        c.set("counter_hit", sid == 1953, 0)
        low = (sid == 2093) & (c.hp < foe(c.hp))
        stun = c.afflict(low, 5, 3)
        c.afflict(stun, 3, 3)
        forge = c.get("fire_forge") + 1
        c.set("fire_forge", low & ~stun, jnp.minimum(3, forge) if book.openseer else forge)
        c.heal((sid == 2093) & (c.status > 0).any(), c.cap // 3)
        sword = sid == 1829
        c.deal(sword & (foe(c.status[:, 3]) > 0), c.get("resolve") * 10, true=True)
        fire = c.rules.element_index[3]
        allies = c.rules.relations[fire, c.team_builds[:, :, 6], 1] > 1
        allies &= c.s.present & (jnp.arange(c.rules.size) != c.s.active[:, None])
        c.set("resolve", sword, jnp.minimum(20, c.get("resolve") + 2 + allies.sum(-1)))
        c.heal((sid == 1972) & (c.get("age") == 1) & ~(c.status > 0).any(-1), c.cap // 3)
        flower = (c.get("risk") > 0) & (c.get("hope") >= 0)
        c.set("hope", flower, jnp.minimum(100, c.get("hope") + 2 * c.get("risk")))
        gain = (sid == 1723) & (c.get("age") == 1) & ~foe(c.used)
        open_shields(c, gain, gain)
        angel = sid == 1579
        judgement(c, angel & (c.get("judged") == 0) & ~(c.stage > 0).any(-1))
        forgive(c, angel & (c.get("forgiven") == 0) & (c.hp * 2 < c.cap))
        for key in ("ice_spell", "royal_amp", "royal_pink", "royal_suppress"):
            c.set(key, c.get(key) > 0, c.get(key) - 1)
