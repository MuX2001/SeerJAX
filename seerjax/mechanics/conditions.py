"""Status IDs in move arguments are client indices. State uses the internal condition IDs."""

import jax.numpy as jnp

from ..engine.context import choose, foe, staged
from ..engine.program import Phase as P
from ..engine.program import Source as S
from .marks import clear_pp

CLIENT_TO_ENGINE = (
    5,
    1,
    3,
    0,
    12,
    2,
    7,
    6,
    8,
    9,
    10,
    11,
    0,
    19,
    36,
    16,
    4,
    0,
    0,
    17,
    18,
    39,
    20,
    21,
    22,
    23,
    24,
    13,
    14,
    15,
    25,
    28,
    38,
    29,
    33,
    26,
    0,
    31,
    37,
    34,
    30,
    0,
    32,
    35,
    27,
)
CONTROL = (5, 6, 7, 8, 9, 13, 16, 17, 20, 21, 30, 34)
RANDOM = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 18)


def code(indices):
    return jnp.array(CLIENT_TO_ENGINE)[indices]


def random_pair(c, mask):
    """Two different draws without replacement for the current action."""
    i = c.draw_shared(mask, len(RANDOM))
    j = c.draw_shared(mask, len(RANDOM) - 1)
    kinds = jnp.array(RANDOM)
    a = c.afflict(mask, kinds[i])
    b = c.afflict(mask, kinds[j + (j >= i)])
    return a | b


def register_status(book):
    book.fields(
        "lock_up",
        "lock_down",
        "watch_clear",
        "watch_stages",
        "aura_lower",
        "switch_burn",
        "switch_random",
        "lower_wind",
        "wind_drain",
        "convert_damage",
        "guard_heal",
        "steal_three",
        "turn_retaliate",
        "curse_control",
        "on_status",
        "no_priority",
        timed=True,
    )
    book.fields("lower_mode", "counter_kind", "invert_defense")
    book.fields("silence_damage", "silence_status", timed=True)
    book.fields("evade_attack", "sleep_counter", "watch_dispel", timed=True)
    book.fields("evade_move", "blocked_status_once")
    book.fields("deny_attack", "mute_attack", team=True)

    @book.on(P.DAMAGE)
    def suppress_damage(c):
        blocked = (c.status[:, 28] > 0) | (c.get("silence_damage") > 0)
        c.damage = jnp.where(blocked, 0, c.damage)

    @book.on(P.BEFORE_USE)
    def consume(c):
        attack = c.used & c.attack
        once = c.used & ~c.attack & (c.get("blocked_status_once") > 0)
        deny = attack & (c.get("deny_attack") > 0)
        c.blocked |= once | deny
        c.set("blocked_status_once", once, 0)
        c.set("deny_attack", deny, c.get("deny_attack") - 1)
        c.muted |= attack & (c.get("mute_attack") > 0)
        c.set("mute_attack", attack, 0)

    @book.on(P.HIT, S.EFFECT, 1047, 1235, 1322, 1365, 1786)
    def sleep(c):
        cast = c.hit & c.effect(1047, 1365)
        lost = (c.cap - c.hp) * 100 // c.cap
        pct = c.arg(1047) + c.arg(1365) + lost // jnp.maximum(1, c.arg(1365, 2)) * c.arg(1365, 3)
        ok = c.afflict(c.chance(cast, pct), code(c.arg(1047, 1) + c.arg(1365, 1)))
        c.drain(cast & ~ok & c.effect(1047), foe(c.cap) // jnp.maximum(1, c.arg(1047, 2)))
        c.set("evade_move", c.hit & c.effect(1235), c.move)
        c.grant("evade_attack", c.hit & c.effect(1235), c.arg(1235))
        c.grant("sleep_counter", c.hit & c.effect(1322), c.arg(1322))
        c.grant("watch_dispel", c.hit & c.effect(1786), c.arg(1786))

    @book.on(P.BEFORE_USE, S.EFFECT, 1235)
    def evade(c):
        pct = c.rules.book.argument(c.get("evade_move"), 1235, 1)
        active = (c.get("evade_attack") > 0) & foe(c.hit & c.attack & ~c.sure)
        c.hit &= ~foe(c.chance(active, pct))

    @book.on(P.RECEIVED, S.EFFECT, 1235, 1322)
    def counter(c):
        proc = (c.get("sleep_counter") > 0) & foe(c.strike)
        asleep = c.afflict(proc, 8)
        c.boost(foe(proc & ~asleep), -1)
        failed = (c.get("evade_attack") > 0) & foe(c.strike)
        count = c.rules.book.argument(c.get("evade_move"), 1235, 2)
        clear_pp(c, c.sample_slots(c.pp > 0, foe(failed * count)))

    @book.on(P.AFTER_USE, S.EFFECT, 1786)
    def dispelled(c):
        c.set("mute_attack", foe(c.cleared & (c.s.effect("watch_dispel") > 0)), 1)

    @book.on(P.MASK)
    def silence(c):
        if not book.openseer_extras:
            c.available &= ~((c.status[:, 25] > 0)[:, None] & (jnp.arange(5) == 4))
        c.can_swap &= (c.status[:, 17] == 0) & (c.status[:, 38] == 0)

    @book.on(P.PRIORITY, S.EFFECT, 2504)
    def restrict(c):
        # The optional rules apply bind after the overclock bonus.
        bound = c.off if book.openseer_extras else c.status[:, 14] > 0
        c.priority = jnp.where(
            bound
            | (c.get("no_priority") > 0)
            | foe(c.skill & c.effect(2504) & (c.get("spent") == 0)),
            jnp.minimum(0, c.priority),
            c.priority,
        )

    @book.on(P.READY)
    def restrict_use(c):
        control = (*CONTROL, CLIENT_TO_ENGINE[19]) if book.openseer_extras else CONTROL
        c.used &= ~(
            (c.status[:, jnp.array(control)] > 0).any(-1)
            | ((c.get("curse_control") > 0) & (c.status[:, 28] > 0))
            | (c.get("stagger") > 0)
        )
        if book.openseer_extras:
            return
        c.aim = jnp.where(
            (c.status[:, 18] > 0) & c.attack | (c.status[:, 15] > 0) & ~c.attack, 0, c.aim
        )

    if book.openseer_extras:

        @book.on(P.PRIORITY, S.EFFECT, 1804)
        def inverted_speed(c):
            active = foe(c.attack & (c.get("invert_defense") > 0))
            stage = c.stage[:, 4]
            speed = c.stats[:, 5]
            delta = staged(speed, -jnp.abs(stage)) - staged(speed, stage)
            c.speed += jnp.where(active, delta, 0)

        @book.on(P.HIT, S.EFFECT, 1804)
        def charge(c):
            c.grant("invert_defense", c.hit & c.effect(1804), c.arg(1804))

    @book.on(P.POWER, S.EFFECT, 842, 1640, 1804, 2485, 2590)
    def power(c):
        c.extra += c.effect(842) * (c.stage > 0).any(-1) * 50
        c.guaranteed |= c.effect(1640) & (c.hp == c.cap)
        invert = c.get("invert_defense") > 0
        c.def_stage = jnp.where(invert, -jnp.abs(c.def_stage), c.def_stage)
        spend = c.used & c.attack if book.openseer_extras else c.strike
        c.set("invert_defense", invert & spend, c.get("invert_defense") - 1)
        clear = foe(c.strike & c.effect(2485)) & (c.guard > 0) & (c.barrier > 0)
        c.guard = jnp.where(clear, 0, c.guard)
        c.barrier = jnp.where(clear, 0, c.barrier)
        c.afflict(foe(clear), 5)
        c.afflict(foe(clear), 7)
        percent = c.arg(2590) + c.arg(2590, 1) * c.get("mirrors")
        c.extra += percent

    @book.on(P.HIT, S.EFFECT, 2590)
    def mirrors(c):
        percent = c.arg(2590) + c.arg(2590, 1) * c.get("mirrors")
        c.drain(c.strike & c.effect(2590), foe(c.cap) * percent // 100)

    @book.on(
        P.HIT,
        S.EFFECT,
        99,
        453,
        547,
        553,
        636,
        936,
        937,
        1040,
        1092,
        1187,
        1231,
        1248,
        1401,
        1447,
        1482,
        1605,
        1868,
        1959,
        2001,
        2068,
        2096,
        2158,
        2176,
        2409,
        2410,
        2430,
        2505,
        2530,
        2533,
    )
    def status(c):
        has = c.effect
        high = foe((c.stage > 0).any(-1))
        affected = (c.status > 0).any(-1)
        live = foe(c.hp) > 0
        form = c.get("form")
        converted = (form > 0) & foe(affected) & has(2410)
        c.guard += jnp.where(c.hit & has(2410) & (form == 2), foe(c.guard) * 99 // 100, 0)
        c.grant("heal_block", foe(c.hit & has(2410) & (form == 3)), 1)
        c.afflict(c.hit & converted, jnp.where(form == 2, 6, 7), convert=True)
        clear = c.hit & has(2158, 636) & affected
        c.status = choose(clear, 0, c.status)
        # At most one of these mutually exclusive primary rolls per move.
        direct = has(936, 937, 1187, 1231, 1482, 1605, 1959, 2068, 2096, 2176, 2530, 2533)
        kinds = sum(
            c.arg(i, 1)
            for i in (936, 937, 1187, 1231, 1482, 1605, 1959, 2068, 2096, 2176, 2530, 2533)
        )
        attempt = (
            direct
            | clear
            | (has(553) & c.crit)
            | (has(1040) & live)
            | (has(1092) & c.last)
            | (has(1248) & foe(affected))
        )
        attempt |= (
            (has(1401) & c.last) | (has(1447) & (3 * c.hp > c.cap)) | (has(1868) & foe(c.switched))
        )
        attempt |= (has(2001) & high) | (has(2409) & (form > 0)) | (has(2430) & (c.dealt == 0))
        once = has(2505) & (c.get("spent") == 0) & (c.stats[:, 5] >= 170)
        attempt |= once | has(99)
        c.set("spent", c.hit & (once | has(2504)), 1)
        kinds += (
            c.arg(2158)
            + c.arg(636, 1)
            + c.arg(553, 1)
            + c.arg(1040, 1)
            + c.arg(1092)
            + c.arg(1248, 1)
            + c.arg(1401, 1)
        )
        kinds += (
            c.arg(1447, 2)
            + c.arg(1868, 1)
            + c.arg(2001, 1)
            + c.arg(2430)
            + c.arg(2505)
            + has(2409) * jnp.where(form == 2, 7, 6)
            + has(99) * 10
        )
        cast = c.hit & attempt
        burn = foe(c.status[:, 3] > 0)
        ok = c.afflict(
            c.chance(cast, jnp.where(has(1401), 60, 100)), code(kinds), jnp.where(has(2001), 3, 2)
        )
        failed = cast & ~ok
        c.afflict((failed | (c.hit & ~foe(c.switched))) & has(1868), 14)
        c.grant("block_status", foe(failed & has(936)), 2)
        c.grant("turn_prio", foe(failed & has(937)), 3)
        c.grant("attack_immune", cast & has(2096) & (~ok | burn), 2)
        c.grant("crit", failed & has(1401), 3)
        c.deal(failed & has(1231), foe(c.cap) // 3)
        c.deal(failed & has(1092), c.hp // 2)
        c.deal(failed & has(1959), c.dealt, true=True)
        c.boost(failed & has(1040), 1)
        c.restore(failed & has(2533), 2)
        c.status = choose(failed & has(2530), 0, c.status)
        slot = jnp.argmax(c.kit[:, :, 3], -1)
        clear_pp(c, foe(failed & has(2176))[:, None] & (jnp.arange(5) == slot[:, None]))
        c.set("automatic", c.hit & has(1187, 1482, 2068), failed)
        both = (c.hit & has(547)).any()
        c.status = c.status.at[:, 26].set(jnp.where(both, 4, c.status[:, 26]))

    @book.on(
        P.HIT,
        S.EFFECT,
        128,
        479,
        741,
        914,
        927,
        933,
        991,
        1155,
        1240,
        1294,
        1311,
        1440,
        1469,
        1475,
        1510,
        1683,
        1684,
        1834,
        1842,
        1886,
        2039,
        2040,
        2161,
        2243,
        2271,
        2320,
        2351,
        2355,
        2529,
    )
    def auras(c):
        has = c.effect
        for i, name in (
            (128, "convert_damage"),
            (741, "immune_large"),
            (927, "guard_heal"),
            (1311, "on_status"),
            (1469, "guard_extra"),
            (1475, "guard_percent"),
            (1510, "switch_random"),
            (1683, "lock_up"),
            (1842, "wind_drain"),
            (1886, "watch_clear"),
            (2039, "watch_stages"),
            (2040, "switch_burn"),
            (2161, "lower_wind"),
            (2271, "watch_stages"),
            (2320, "aura_lower"),
            (2355, "turn_retaliate"),
        ):
            c.grant(name, c.hit & has(i), c.arg(i))
        c.set("resist_pct", c.hit & has(1475), c.arg(1475, 1))
        c.set("bonus_pct", c.hit & has(1469), c.arg(1469, 1))
        c.grant("charges", c.hit & has(1440), 2)
        c.grant("turn_charge", c.hit & has(1834), 1)
        c.grant("lock_down", foe(c.hit & has(1684)), 3)
        c.grant("curse_control", foe(c.hit & has(2529)), 4)
        c.grant("block_next", foe(c.hit & has(914)) & (c.status[:, 2] > 0), 1)
        c.set("lower_mode", c.hit & has(2320), c.move)
        c.set("counter_kind", c.hit & has(2039, 2271), jnp.where(has(2039), 16, 9))
        if not book.openseer_extras:
            c.set("invert_defense", c.hit & has(1804), 2)
        c.grant("extra_fixed", c.hit & has(1240) & (foe(c.hp) > 0), c.cap // 3)
        c.grant("next_crit", c.hit & has(933) & (foe(c.hp) > 0), 1)
        c.grant("next_dodge", c.hit & has(991) & (foe(c.hp) > 0), 1)
        c.grant("revive", c.hit & has(2243) & c.first, 1)
        changed = c.boost(foe(c.hit & has(2351)) & (c.hp > 0), -1)
        c.grant("skill_lock", foe(c.hit & has(2351)) & ~changed, 2)
        cost = c.hit & has(479)
        c.hurt(cost, jnp.minimum(300, c.hp - 1), true=True)
        c.deal(cost, 300)
        ramp = c.hit & has(1155)
        c.set("combo", ramp, jnp.minimum(4, c.get("combo") + 1))
        c.deal(ramp, c.cap * (20 + 10 * c.get("combo")) // 100)
        reset = c.hit & has(1294)
        changed = (c.stage != 0).any() | (c.guard > 0).any()
        c.stage = jnp.where(reset.any(), 0, c.stage)
        c.guard = jnp.where(reset.any(), 0, c.guard)
        landed = random_pair(c, reset & changed)
        c.grant("next_drain", reset & ~landed, 1)

    @book.on(P.AFTER_USE)
    def passive(c):
        c.drain(
            c.used & (c.get("wind_drain") > 0),
            jnp.where(foe(c.hp) * 2 < foe(c.cap), 450, 300),
            percent=False,
        )
        c.deal(c.used & ~c.effect(1240), c.get("extra_fixed"))
        c.set("extra_fixed", c.used & ~c.effect(1240), 0)
        low = c.hp * 2 < c.cap
        gain = c.heal(c.used & (c.get("guard_heal") > 0), c.cap, skill=True)
        c.deal(low, gain)
        changed = c.change(foe(c.used & (c.get("lower_wind") > 0)), [-2, -2, -2, -2, 0, 0])
        c.grant("next_amp", c.used & (c.get("lower_wind") > 0) & ~foe(changed), 100)
        mode = c.get("lower_mode")
        argument = c.rules.book.argument
        vec = jnp.stack([argument(mode, 2320, i) for i in range(1, 7)], -1)
        changed = c.change(foe(c.used & (c.get("aura_lower") > 0)), foe(vec))
        c.grant(
            "block_attack",
            ~changed & foe(c.used & (c.get("aura_lower") > 0)),
            foe(1 + argument(mode, 2320, 7)),
        )
        c.boost(c.used & ~c.attack & foe(c.get("on_status") > 0), -1)

    @book.on(P.ENTER)
    def on_switch(c):
        random_pair(c, (c.get("switch_random") > 0) & foe(c.voluntary))
        c.afflict((c.get("switch_burn") > 0) & foe(c.voluntary), 28)

    @book.on(P.END)
    def status_tick(c):
        if book.openseer_extras:
            return
        dot = (c.status[:, 1:5] > 0).sum(-1)
        c.hurt(dot > 0, c.cap * dot // 8, true=True)
