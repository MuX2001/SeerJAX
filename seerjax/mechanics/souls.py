"""Soul effects. Keys are effect-icon IDs, independent of team selection and policy."""

import jax.numpy as jnp

from ..engine.context import choose, foe
from ..engine.program import Phase as P
from ..engine.program import Source as S
from .conditions import code
from .marks import active_marks

BROTHERS = (2512, 2520, 2530)


def standby_recovery(reserve):
    """Each distinct contributing standby species restores 15 HP to its own side."""
    if not isinstance(reserve, tuple) or len(reserve) != 2:
        raise ValueError("expected an explicit standby list for each side")
    for bag in reserve:
        if (
            not isinstance(bag, tuple)
            or any(type(pid) is not int or pid not in BROTHERS for pid in bag)
            or len(set(bag)) != len(bag)
        ):
            raise ValueError("unsupported or repeated standby species")
    return tuple(15 * len(bag) for bag in reserve)


def wind_2151(base_cap, speed, count, attack):
    """Attack-count branch only. No stacking on the previous temporary cap."""
    count = jnp.minimum(4, count + jnp.asarray(attack, dtype=jnp.int32))
    percent = jnp.where(count > 0, 40 + count * 20, 0)
    return count, base_cap + speed * percent // 100


def locked_2059(remaining, form):
    """End tick for exactly one duration extender and a locked destination form."""
    remaining = jnp.maximum(0, remaining - 1)
    return remaining, jnp.where(remaining > 0, 150, 151), jnp.where(remaining > 0, remaining, form)


def evolve(c, mask):
    path = (c.get("path") + jnp.where(c.get("reverse") > 0, 2, 1)) % 3
    c.set("path", mask, path)
    c.restore(mask & (path == 0), 100)
    c.boost(mask & (c.get("path_up") > 0), 1)
    c.set("path_up", mask, 0)


def register_tianfeng(book):
    # fx_b1.cpp:79,682. The number of activations and the number of entries
    # are distinct. A failed stat drop triggers even after six activations.
    book.fields("tianfeng_activations", persistent=True)
    book.fields("entry_buff", public=True)
    book.public.add("entries")

    def activate(c, mask):
        c.set("tianfeng_activations", mask, c.get("tianfeng_activations") + 1)
        c.set("entry_buff", mask, 2)

    @book.on(P.SELECT, S.SOUL, 2090)
    def appear(c, m):
        activate(c, m & (c.get("age") == 0) & (c.get("tianfeng_activations") != 6))

    @book.on(P.START, S.SOUL, 2090)
    def repeat(c, m):
        high = m & (2 * c.hp > c.cap)
        changed = c.change(foe(high), [-1, 0, -1, 0, -1, 0])
        failed = high & ~foe(changed)
        activate(c, failed)
        c.status = choose(failed, 0, c.status)

    @book.on(P.TICK, S.SOUL, 2090)
    def expire(c, m):
        c.set("entry_buff", m, jnp.maximum(0, c.get("entry_buff") - 1))


def register(book):
    register_sand(book)
    if book.openseer_extras:
        # Frozen 9417bbca: all seven 1888 IR actions are UNKNOWN. Accept the
        # binding for explicit fixtures without inventing a priority bonus.
        book.supported[S.SOUL].add(1888)
        book.fields("lyric_snapshot")

        @book.on(P.END, S.SOUL, 306)
        def brothers(c, m):
            # fx_e1.cpp:47,142. Each family contributes at most once.
            present = c.s.present & ~c.s.vanished
            ids = c.team_builds[:, :, 0]
            families = ((1941, 2512, 3074), (1929, 2520, 3087), (1970, 2530, 3060))
            count = sum(
                (present & ((ids == a) | (ids == b) | (ids == d))).any(-1).astype(jnp.int32)
                for a, b, d in families
            )
            c.heal(m, 15 * count)

    if book.openseer:
        book.fields("lyric_entry")
    book.fields(
        "reborn",
        "rekindle",
        "rescue",
        "role",
        "lost_speed",
        "mirrors",
        "mirror_credit",
        "guali",
        "spent",
        "tao",
        persistent=True,
    )
    book.fields("feathers", "star_energy", "lightning", "star", "previous_slot", team=True)
    book.fields(
        "path",
        "reverse",
        "path_up",
        "blocked_red",
        "form",
        "window",
        "destination",
        "duel",
        "lyric",
        "wind_count",
        "wind_full",
        public=True,
    )
    book.fields("ice", persistent=True, public=True)
    book.fields(
        "priority_j",
        "fixed_j",
        "wind_amp",
        "low",
        "missed_checks",
        "field_high",
        "oscar_amp",
        "light_count",
        "puni_hp",
        "lyric_new",
        "ice_damage",
    )
    if book.openseer_extras:
        book.fields("blade_boost", "moon", timed=True)
        register_tianfeng(book)
    else:
        book.fields("blade_boost", "entry_buff", "moon", timed=True)

    @book.on(P.OPEN)
    def initialize_team(c):
        soul = c.team_builds[:, :, 1]
        x = c.s.stats
        defense = (x[:, :, 2] + x[:, :, 4]) * 15 // 100
        x += ((soul == 2144) * defense)[..., None] * jnp.array([1, 1, 1, 1, 1, 0])
        x = jnp.where((soul == 1862)[..., None], x.sum(-1, keepdims=True) // 2, x)
        first = jnp.arange(c.rules.size) == 0
        bonus = jnp.where(
            first[None, :, None], jnp.array([0, 100, 0, 0, 0, 0]), jnp.array([0, 0, 0, 0, 0, 100])
        )
        x += (soul == 2149)[..., None] * bonus
        c.set_opening_stats(x)
        c.set("feathers", c.has(1930), 7)
        c.set("star", c.has(1844), jnp.max(jnp.where(soul == 1844, c.team_builds[:, :, 4], 0), -1))

    @book.on(P.LEAVE)
    def leave(c):
        c.set("previous_slot", c.leaving, c.s.active + 1)
        c.set("duel", (c.leaving & (c.get("duel") > 0)).any(), 0)

    @book.on(P.ENTER, S.SOUL, 2097)
    def duel(c, m):
        c.set("duel", (m & c.entered).any(), 1)

    @book.on(P.ENTER, S.SOUL, 2149)
    def weapon(c, m):
        c.set("role", m & c.entered & (c.get("entries") == 1), (c.s.active == 0).astype(jnp.int32))
        primary = m & c.entered & (c.get("role") == 1)
        c.status = choose(jnp.broadcast_to(primary.any(), (2,)), 0, c.status)
        c.grant("immune", primary, 2)
        c.grant("blade_boost", primary, 2)

    @book.on(P.ENTER, S.SOUL, 1862)
    def invert(c, m):
        c.set("pp_inverted", m & c.entered, 1)

    if not book.openseer_extras:

        @book.on(P.ENTER, S.SOUL, 2090)
        def entry(c, m):
            c.set("entry_buff", m & c.entered & (c.get("entries") < 6), 2)

    @book.on(P.ENTER, S.SOUL, 753, 2125)
    def clear(c, m):
        target = foe(c.entered & m & ((c.soul == 753) | (active_marks(c) > 0).any()))
        cleared = c.clear_turns(target)
        c.grant("block_next", cleared, 1)
        c.heal(foe(target & ~cleared) & (c.soul == 2125), 100)

    @book.on(P.MASK, S.SOUL, 1862, 2149)
    def pp_mask(c, m):
        c.available |= m[:, None] & ((c.soul == 1862)[:, None] | (c.kit[:, :, 0] == 38568))

    @book.on(P.MASK, S.SOUL, 2072)
    def serenity(c, m):
        c.available |= (m & (c.get("serenity") > 0))[:, None]

    def first_slot(c):
        return (
            (c.soul == 2038)
            & c.voluntary
            & ~c.has(2144).any()
            & (c.kit[:, 0, 9] > 0)
            & (c.pp[:, 0] > 0)
        )

    def auto_skill(c, auto):
        c.skill |= auto
        c.slot = jnp.where(auto, 0, c.slot)
        c.set("lyric_new", ~c.off, auto)

    if book.openseer:

        @book.on(P.ENTER, S.SOUL, 2038)
        def select_entry(c, m):
            # H_ENTER precedes H_APPEAR's PP restoration. A zero-PP entry
            # cannot retroactively gain an automatic action after restoration.
            c.set("lyric_entry", m & c.entered, first_slot(c))

        @book.on(P.SELECT, S.SOUL, 2038)
        def opening(c, m):
            auto_skill(c, m & (c.get("lyric_entry") > 0) & c.voluntary)
    else:

        @book.on(P.SELECT, S.EFFECT, 2373, 2374)
        def lyric(c):
            auto_skill(c, first_slot(c))

    @book.on(P.SELECT)
    def forced_fifth(c):
        redirect = (c.get("duel") > 0) & c.skill
        c.slot = jnp.where(redirect, 4, c.slot)
        c.skill &= ~redirect | (c.kit[:, 4, 9] > 0)
        c.set("duel", redirect, 0)

    @book.on(P.START, S.SOUL, 2151)
    def wind(c, m):
        full = m & (c.hp == c.cap)
        c.set("wind_full", full, jnp.minimum(4, c.get("wind_full") + 1))
        c.set("wind_amp", m, jnp.where(full, 40 + c.get("wind_full") * 20, 0))

    @book.on(P.START, S.SOUL, 753)
    def eternity(c, m):
        c.set("force_first", m & (c.hp > foe(c.hp)), 1)
        c.grant("immune", m, 1)
        c.grant("immune_down", m, 1)
        c.set("puni_hp", m, c.hp)

    @book.on(P.START, S.SOUL, 2097)
    def knight(c, m):
        high = m & (c.hp > foe(c.hp))
        c.boost(high, 1)
        c.restore(high, 4)
        c.speed = jnp.maximum(0, c.speed - c.get("lost_speed"))

    @book.on(P.START, S.SOUL, 1905)
    def compare(c, m):
        stats = c.stats
        tests = jnp.stack(
            (c.hp + stats[:, 5], stats[:, 1] + stats[:, 3], stats[:, 2] + stats[:, 4]), -1
        )
        lower = (tests < foe(tests)) & m[:, None]
        delta = -lower[:, [1, 2, 1, 2, 0, 0]].astype(jnp.int32)
        before = c.stage
        c.change(foe(m), foe(delta))
        diff = foe(c.stage != before)
        missed = 3 - (diff[:, [0, 1, 4]] | diff[:, [2, 3, 5]]).sum(-1)
        c.set("missed_checks", m, missed)
        all_missed = m & (missed == 3)
        c.clear_turns(foe(all_missed))
        c.restore(all_missed & foe((c.pp > 0).any(-1)), 1)
        c.pp = jnp.maximum(0, c.pp - foe(all_missed)[:, None])

    @book.on(P.START, S.SOUL, 2033)
    def celestial(c, m):
        full = (c.stage > 0).all(-1)
        c.set("field_high", m, full)
        c.boost(m & ~full, 1)
        c.grant("immune", m & (c.pp <= 1).any(), 1)

    if not book.openseer_extras:

        @book.on(P.START, S.SOUL, 2090)
        def imperial(c, m):
            high = m & (c.hp * 2 > c.cap)
            changed = c.change(foe(high), [-1, 0, -1, 0, -1, 0])
            repeat = high & ~foe(changed)
            c.grant("entry_buff", repeat & (c.get("entries") < 6), 2)
            c.status = choose(repeat, 0, c.status)
            c.grant("less_heal", foe(m & (c.get("entry_buff") > 0) & (c.get("entries") >= 4)), 1)

    @book.on(P.START, S.SOUL, 2144)
    def immunity(c, m):
        protected = m & ~(c.stage > 0).any(-1)
        c.grant("charges", protected, 1)

    @book.on(P.START, S.SOUL, 2146)
    def thunder(c, m):
        c.set("light_count", m, foe((c.stage > 0).sum(-1)))

    @book.on(P.START, S.SOUL, 2150)
    def moon(c, m):
        c.set("low", m, 2 * c.hp < c.cap)

    @book.on(P.START, S.SOUL, 959)
    def judgement(c, m):
        raised = (c.stage > 0).any(-1)
        c.priority += m & ~foe(raised)
        removed = foe(m) & raised & (c.get("lock_up") == 0)
        c.stage = choose(removed, jnp.minimum(0, c.stage), c.stage)
        c.afflict(foe(removed), 8)

    @book.on(P.POWER, S.SOUL, 959)
    def punishment(c, m):
        c.generic_amp += 50 * (m & c.first)
        c.cut += 50 * (m & foe(c.first))

    @book.on(P.BATTLE_END, S.SOUL, 959)
    def final_judgement(c, m):
        target = foe(m & (c.hp == 0))
        removed = target & (c.stage > 0).any(-1) & (c.get("lock_up") == 0)
        c.stage = choose(removed, jnp.minimum(0, c.stage), c.stage)
        c.afflict(foe(removed | c.clear_turns(target)), 8)

    @book.on(P.PRIORITY)
    def priority(c):
        c.priority += c.get("priority_j")
        c.priority += (c.soul == 2149) * (
            c.attack * (c.get("role") == 1) + 2 * (c.get("blade_boost") > 0)
        )
        c.priority += (c.soul == 2097) & (c.hp < foe(c.hp))
        c.priority += (c.soul == 2090) & (c.hp * 2 < c.cap)
        c.priority += c.get("low")
        c.priority += jnp.where(c.get("missed_checks") >= 2, c.get("missed_checks"), 0)
        c.priority += (c.soul == 2146) & c.attack & (c.get("light_count") == 0)

    if book.openseer_extras:

        @book.on(P.PRIORITY, S.SOUL, 2059)
        def web_priority(c, m):
            c.priority += m & (c.get("form") == 3)

        @book.on(P.BEFORE_USE, S.SOUL, 2059)
        def web_attack(c, m):
            # Internal form 2 is light, form 3 chaos (OpenSeer w[2] = 1, 2).
            active = m & c.attack & (c.get("form") != 0)
            chaos = c.get("form") == 3
            element = c.rules.element_index
            c.kind = jnp.where(active, jnp.where(chaos, element[222], element[12]), c.kind)
            c.guaranteed |= active & chaos
            c.generic_amp += 100 * (active & chaos)

    @book.on(P.BEFORE_USE, S.SOUL, 2151)
    def wind_cap(c, m):
        if book.openseer_extras:
            # The frozen IR marks the cap-changing action as UNKNOWN.
            return
        cast = m & c.used & c.attack
        n, cap = wind_2151(c.base, c.stats[:, 5], c.get("wind_count"), cast)
        c.set("wind_count", cast, n)
        c.cap = jnp.where(cast, cap, c.cap)

    @book.on(P.BEFORE_USE, S.SOUL, 1862)
    def cleanse(c, m):
        clean = m & c.used & (c.pp_before > 0)
        c.status = choose(clean, 0, c.status)
        c.grant("charges", clean, 1)

    @book.on(P.BEFORE_USE, S.SOUL, 1967)
    def martial_damage(c, m):
        divisor = jnp.where(c.get("path") == 1, 3, 6)
        c.deal(c.used & m, foe(c.cap) // divisor, percent=True)
        c.hit &= (c.hp > 0).all()

    @book.on(P.BEFORE_USE, S.EFFECT, 2125)
    def deny(c):
        m = c.soul == 1030
        # Every configured Oscar carries 37198 with passive 2125.
        c.blocked |= foe(m) & ~c.attack & (foe(c.kit[:, :, 0]) == 37198).any(-1)

    @book.on(P.AFTER_USE, S.SOUL, 2144)
    def suppress(c, m):
        live = m & (c.hp > 0)
        active = live & (c.used & c.first).any()
        slot = c.pp.argmin(-1)
        empty = (c.pp == 0).any(-1)
        c.pp = jnp.maximum(0, c.pp - (jnp.arange(5) == slot[:, None]) * foe(active)[:, None])
        c.restore(active & foe(empty), 100)
        c.grant("blade_boost", active & foe(empty), 2)
        gain = c.heal(live & (c.used & c.last).any(), (c.stats[:, 2] + c.stats[:, 4]) // 4)
        c.deal(gain > 0, gain, percent=True)

    @book.on(
        P.POWER, S.SOUL, 1967, 1930, 2146, 2149, 2033, 2090, 2150, 1030, 2151, 2038, 2097, 1971
    )
    def attack(c, m):
        sid = c.soul
        c.generic_amp += jnp.where(sid == 1967, jnp.where(c.get("path") == 2, 100, 50), 0)
        c.generic_amp += 50 * ((sid == 2149) & (c.get("role") == 1))
        c.critical_immune |= sid == 2149
        c.pierce |= sid == 2149
        c.generic_amp += c.get("wind_amp") + 100 * c.get("oscar_amp") + 100 * c.get("low")
        verses = c.get("lyric_snapshot" if book.openseer_extras else "lyric")
        c.cut += jnp.where(sid == 2038, 15 * verses, 0)
        c.ignore |= ((sid == 2097) & (c.hp < foe(c.hp))) | (sid == 1971)
        c.reduce += 60 * (sid == 1971)
        feathers = 5 * (c.alive - 1) * (sid == 1930)
        c.extra += feathers
        c.reduce += feathers
        pct = (sid == 2033) * jnp.where((c.pp <= 1).any(), 30, 15)
        c.generic_amp += pct
        c.cut += pct
        buff = (sid == 2090) & (c.get("entry_buff") > 0)
        c.max_damage = jnp.where(buff, c.cap // 4, c.max_damage)
        c.critical_immune |= buff & (c.get("entries") >= 3)
        c.generic_amp += 100 * (buff & (c.get("entries") >= 2))
        c.power *= 1 + ((sid == 2090) & (2 * c.hp < c.cap))
        c.cut = jnp.where(
            foe((sid == 2146) & (c.get("light_count") == 0)), jnp.minimum(30, c.cut), c.cut
        )

    @book.on(P.POWER, S.SOUL, 1905)
    def counter(c, m):
        rel = jnp.asarray(c.rules.relations)[c.element, foe(c.element), 0]
        c.extra = jnp.where(m, c.extra * jnp.clip(foe(rel), 1, 2), c.extra).astype(jnp.int32)
        c.reduce = jnp.where(m, 100 - (100 - c.reduce) / jnp.clip(rel, 1, 2), c.reduce).astype(
            jnp.int32
        )

    @book.on(P.DAMAGE, S.SOUL, 2150)
    def mirrors(c, m):
        raw = foe(c.damage)
        reduce = raw * jnp.minimum(50, raw * 100 // jnp.maximum(1, c.hp)) // 100
        c.damage -= foe(m * reduce)
        c.set("mirror_credit", m, c.get("mirror_credit") + reduce)

    @book.on(P.DAMAGE, S.SOUL, 1967)
    def martial(c, m):
        path = c.get("path")
        cond = jnp.select(
            [path == 0, path == 1],
            [c.get("age") <= 10, foe(c.get("age")) > 2],
            default=~foe(c.crit),
        )
        incoming = m & foe(c.strike)
        block = incoming & cond & (c.get("reverse") == 0)
        c.set("blocked_red", block, c.get("blocked_red") + foe(c.damage))
        c.damage = jnp.where(foe(block), 0, c.damage)
        reflect = incoming & (c.get("reverse") > 0)
        c.deal(reflect, foe(c.damage))
        evolve(c, block | reflect)

    @book.on(P.RECEIVED, S.SOUL, 2149, 753, 1971)
    def receive(c, m):
        attack = m & foe(c.dealt > 0)
        c.deal(attack & (c.soul == 2149) & (c.get("role") == 0), foe(c.dealt), true=True)
        c.grant("block_once", attack & (c.soul == 753), 1)
        amount = foe(c.dealt) * 3 // 2
        c.set("ice_damage", attack & (c.soul == 1971) & (amount < 200), amount)

    @book.on(P.HIT, S.SOUL, 1898)
    def light(c, m):
        convert = m & c.hit & (c.pp_before == c.max_pp) & foe((c.status > 0).any(-1))
        c.afflict(convert, 8, convert=True)
        c.afflict(m & c.hit & ~convert, jnp.where(c.attack, 18, 15))

    @book.on(P.HIT, S.SOUL, 2149)
    def mark(c, m):
        target = foe(c.strike & m)
        if book.openseer_extras:
            target &= (c.hp > 0).all()
        c.set("tao", target, 1)

    if book.openseer_extras:

        @book.on(P.AFTER_USE, S.SOUL, 2149)
        def mark_damage(c, m):
            trigger = m & c.used & c.attack & (c.dealt == 0) & foe(c.get("tao") > 0)
            c.deal(trigger, foe(c.cap) // 2, percent=True)

    @book.on(P.HIT, S.SOUL, 1971)
    def frost(c, m):
        target = m & c.strike & (c.dealt > 0) & foe((c.stage > 0).any(-1) & (c.hp > 0))
        frozen = c.afflict(target, 16)
        c.set("frost", foe(target & (~frozen | (c.get("ice") == 0))), 200)

    def decay_frost(c, mask):
        cost = jnp.maximum(0, 200 - 50 * foe(c.get("ice")))
        c.set("frost", mask, jnp.maximum(0, c.get("frost") - cost))

    @book.on(P.DAMAGE)
    def frost_cap(c):
        limit = c.get("frost")
        capped = (limit > 0) & (c.damage > limit)
        c.damage = jnp.where(capped, limit, c.damage)
        decay_frost(c, capped)

    @book.on(P.LEAVE)
    def remove_frost(c):
        decay_frost(c, c.voluntary)
        c.set("frost", c.hp == 0, 0)

    @book.on(
        P.AFTER_USE, S.SOUL, 1898, 2151, 1967, 1930, 1905, 1030, 2038, 1862, 1017, 2090, 2150, 2146
    )
    def triggers(c, m):
        sid = c.soul
        hit = m & c.strike
        c.deal(c.used & (sid == 1898) & (c.get("fixed_j") > 0), 350)
        wind = c.used & (sid == 2151) & c.attack
        if book.openseer_extras:
            # 2151 IR A_PCT_STAT reads b=60, independently of its step counter.
            c.deal(wind, (c.cap - c.hp) * 60 // 100, percent=True)
        else:
            c.deal(wind, (c.cap - c.hp) * (40 + c.get("wind_count") * 20) // 100)
        c.heal(hit & (sid == 1930), c.dealt * 5 * (c.alive - 1) // 100)
        oscar = hit & (sid == 1030)
        amount = c.heal(oscar, c.dealt * jnp.where(c.get("oscar_amp") > 0, 100, 50) // 100)
        c.set("oscar_amp", oscar, amount < 300)
        c.drain(hit & (sid == 1017) & (c.dealt > 300), 300, percent=False)
        c.set("next_crit", hit & (sid == 1017) & (c.dealt < 300), 1)
        c.drain(hit & (sid == 2090) & (c.dealt > 300), foe(c.cap) // 3)
        c.drain(hit & (sid == 2090) & (c.dealt == 0) & (2 * c.hp < c.cap), foe(c.hp))
        moon = hit & (sid == 2150)
        regain = c.heal(
            moon, c.dealt * jnp.minimum(50, c.dealt * 100 // jnp.maximum(1, c.hp)) // 100
        )
        credit = c.get("mirror_credit") + regain
        c.set("mirrors", sid == 2150, jnp.minimum(4, c.get("mirrors") + credit // 500))
        c.set("mirror_credit", sid == 2150, credit % 500)
        zero = c.used & (sid == 1862) & (c.pp_before == 0)
        c.set("guali", zero, jnp.where(foe(c.hp) <= 0, 0, jnp.minimum(6, c.get("guali") + 1)))
        thunder = (sid == 2146) & c.used & c.attack
        success = c.afflict(c.chance(thunder, c.hp * 100 // c.cap), 5)
        c.drain(thunder & ~success, foe(c.hp) * 70 // 100)
        c.deal(thunder, c.get("light_count") * 70)

    @book.on(P.LETHAL, S.SOUL, 1844, 1017, 753, 2097)
    def survive(c, m):
        lethal = c.lethal if book.openseer_extras else c.lethal & (active(c) > 0)
        keep = lethal & (c.get("endure") > 0)
        c.hp = jnp.where(keep, 1, c.hp)
        c.set("endure", keep, 0)
        revive = (c.hp == 0) & lethal & (c.get("revive") > 0)
        c.set("revive", revive, 0)
        c.hp = jnp.where(revive, c.cap, c.hp)
        fatal = lethal & (c.hp == 0)
        rebirth = c.chance(fatal & (c.soul == 1017) & (c.get("reborn") == 0), 50)
        c.set("reborn", rebirth, 1)
        c.hp = jnp.where(rebirth, c.cap, c.hp)
        c.restore(rebirth, 100)
        c.clear_turns(foe(rebirth))
        c.stage = choose(foe(rebirth), jnp.minimum(0, c.stage), c.stage)
        c.grant("block_status", foe(fatal & ~rebirth & (c.soul == 1017)), 3)
        reset = fatal & (c.soul == 753) & (c.get("rekindle") == 0) & foe(c.acting)
        c.set("rekindle", reset, 1)
        c.hp = jnp.where(reset, c.get("puni_hp"), c.hp)
        last = fatal & (c.soul == 2097) & (c.alive == 1) & (c.stats[:, 5] > c.get("lost_speed"))
        c.set("lost_speed", last, c.get("lost_speed") + 170)
        c.hp = jnp.where(last, 1, c.hp)
        c.set("star_energy", fatal & (c.soul == 1844), c.cap)
        c.set(
            "star_energy",
            fatal & (c.soul != 1844) & (c.get("star_energy") > 0),
            c.get("star_energy") + 300,
        )

    @book.on(P.END, S.SOUL, 1898)
    def end_light(c, m):
        c.set("priority_j", m, c.hp * 2 < c.cap)
        c.set("fixed_j", m, c.hp * 2 > c.cap)
        c.heal(m, 350)

    @book.on(P.END, S.SOUL, 753, 1967, 1905, 2033, 2090, 2146, 1971, 2144, 2038)
    def recovery(c, m):
        sid = c.soul
        live = m & (c.hp > 0)
        puni = live & (sid == 753)
        c.deal(puni, (c.cap - c.hp) // 2)
        c.heal(puni, c.cap // 4)
        pick = c.sample_slots(c.pp < c.maximum, 2 * puni)
        c.pp += pick
        c.heal(live & (sid == 1967), c.cap // jnp.where(c.get("path") == 0, 3, 6))
        c.heal(live & (sid == 1905), c.cap * c.get("missed_checks") // 5)
        c.heal(live & (sid == 2033), c.cap * jnp.where((c.pp <= 1).any(), 30, 15) // 100)
        c.restore(live & (sid == 2033) & (c.get("field_high") == 0) & (foe(c.hp) > 0), 1)
        c.change(live & (sid == 2090) & (c.dealt <= 300), [0, 0, 1, 0, 1, 0])
        emergency = live & (sid == 2146) & (c.hp * 3 < c.cap) & (c.get("rescue") == 0)
        c.heal(emergency, c.cap)
        c.set("rescue", emergency, 1)
        c.clear_turns(foe(emergency))
        c.guard = jnp.where(foe(emergency), 0, c.guard)
        c.set("lightning", emergency, 4)
        amount = c.get("ice_damage")
        c.hurt(~c.off, amount + foe(amount), true=True)
        c.set("ice", (amount > 0) & (sid == 1971), jnp.minimum(3, c.get("ice") + 1))
        c.set("ice_damage", ~c.off, 0)

    @book.on(P.END)
    def team(c):
        bird = jnp.max(jnp.where(c.team_builds[:, :, 1] == 1930, c.s.hp, 0), -1)
        feather = (
            (c.get("feathers") > 0)
            & (c.hp * 2 < c.cap)
            & (c.hp < bird)
            & (c.soul != 1930)
            & (c.hp > 0)
        )
        c.heal(feather & (c.get("blocked_bench") == 0), bird - c.hp)
        c.set("feathers", feather, c.get("feathers") - 1)
        star = (c.get("star_energy") > 0) & (c.hp > 0)
        c.set(
            "star_energy",
            star,
            c.get("star_energy")
            - c.heal(
                star,
                jnp.minimum(
                    c.get("star_energy"), jnp.maximum(150, c.get("star_energy") * 15 // 100)
                ),
            ),
        )

    @book.on(P.TICK, S.SOUL, 2059)
    def tick(c, m):
        n, _, _ = locked_2059(c.get("window"), c.get("destination"))
        c.set("window", m, n)
        c.set("form", m & (n == 0), c.get("destination"))


def active(c):
    return c.s.hp[jnp.arange(2), c.s.active]


def register_sand(book):
    """Soul 2079 tracks the opponent's consecutive move categories and 黯穹之尘."""
    book.fields("dust", public=True)
    book.fields("sand_high", "sand_recover", "foe_category", "gain_dust")

    def acquire(c, mask):
        c.set("dust", mask, 1)
        c.clear_turns(foe(mask & (2 * c.hp < c.cap)))

    @book.on(P.ENTER, S.SOUL, 2079)
    def enter(c, m):
        acquire(c, m & c.entered)

    @book.on(P.START, S.SOUL, 2079)
    def sand(c, m):
        c.set("sand_high", m, 2 * c.hp > c.cap)
        low = m & (2 * c.hp < c.cap)
        relation = c.rules.relations[c.element, foe(c.element), 0]
        self_fifth = c.rules.relations[c.kit[:, 4, 1], c.element, 0]
        c.status = choose(low & (relation > self_fifth), 0, c.status)
        c.priority += 2 * low
        c.priority += (c.attack & (c.get("dust") > 0)) * relation.astype(jnp.int32)

    @book.on(P.BEFORE_USE, S.SOUL, 2079)
    def compare(c, m):
        event = m & foe(c.used)
        previous = c.get("foe_category")
        same = previous == foe(c.category)
        c.grant("charges", event & same, 1)
        c.set("gain_dust", event & ~same & (previous != 0), 1)
        c.set("foe_category", event, foe(c.category))
        c.restore(m & (c.get("dust") > 0) & c.used & c.attack, 2)

    @book.on(P.POWER, S.SOUL, 2079)
    def strike(c, m):
        empowered = m & c.strike & (c.get("dust") > 0)
        c.extra += 80 * empowered
        c.set("dust", empowered, 0)
        high = m & (c.get("sand_high") > 0)
        fifth = c.rules.relations[foe(c.kit[:, 4, 1]), c.element, 0]
        strong = foe(c.factor) > fifth
        c.max_damage = jnp.where(high, c.cap // jnp.where(strong, 4, 2), c.max_damage)
        c.set("sand_recover", m, high & strong)

    @book.on(P.DAMAGE, S.SOUL, 2079)
    def limit(c, m):
        capped = (foe(c.damage) > c.max_damage) & ~foe(c.ignore_cap)
        c.set("sand_recover", m & ~capped, 0)

    @book.on(P.RECEIVED, S.SOUL, 2079)
    def recover(c, m):
        c.heal(m & (c.get("sand_recover") > 0), c.cap // 2)

    @book.on(P.BATTLE_END, S.SOUL, 2079)
    def renew(c, m):
        acquire(c, m & (c.get("gain_dust") > 0))
        c.set("gain_dust", m, 0)

    @book.on(P.HIT, S.EFFECT, 2438, 2439, 1788, 1128)
    def storm(c):
        cast = c.hit & c.effect(2438)
        cleared = foe(c.clear_turns(foe(cast)))
        trigger = cast & (cleared | (100 * c.hp < c.cap * c.arg(2438, 4)))
        for pos in (0, 2):
            c.afflict(c.chance(trigger, c.arg(2438, pos)), code(c.arg(2438, pos + 1)))
        bind = c.hit & c.effect(1788)
        ok = c.afflict(c.chance(bind, c.arg(1788)), code(c.arg(1788, 1)))
        amount = c.cap * c.arg(1788, 2) // 100
        immune = foe(c.get("immune_extra") > 0)
        c.deal(bind & ~ok & ~immune, amount, percent=True)
        c.deal(bind & ~ok & immune, amount, true=True)
        acquire(c, c.hit & c.effect(2439))
        c.set("deny_attack", foe(c.hit & c.effect(1128)) & (c.hp == 0), foe(c.arg(1128)))
