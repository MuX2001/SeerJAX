"""PvP account effects, independent of species and move dispatch."""

import jax.numpy as jnp

from ..engine.context import foe
from ..engine.program import Phase as P
from ..engine.program import Source as S

YINGYI, CHENXI = 0, 1
SUIT_IDS = {"yingyi_caijue": YINGYI, "chenxi_zhixing": CHENXI}
HARD, ASSAULT, FOCUS, INSTANT_KO, PRECISION = range(5)
TRAIT_IDS = {
    "jianying": HARD,
    "qiangxi": ASSAULT,
    "jingshen": FOCUS,
    "shunsha": INSTANT_KO,
    "jingzhun": PRECISION,
}


def register(book):
    book.fields("yingyi_amp")

    @book.on(P.START, S.SUIT, CHENXI)
    def speed(c, match):
        c.speed -= 10 * foe(match & ~(c.status > 0).any(-1))

    @book.on(P.START, S.SUIT, YINGYI)
    def resistance(c, match):
        lost = 100 * (c.cap - c.hp) // c.cap
        c.set("resist_extra", match & (c.barrier == 0), jnp.minimum(25, 5 + 5 * (lost // 15)))

    @book.on(P.POWER, S.SUIT, CHENXI)
    def chenxi(c, match):
        high = 2 * c.hp > c.cap
        c.chenxi_fixed = jnp.where(high, 200, 100)
        c.generic_amp += match * jnp.where(high, 20, 10)
        c.cut += match * jnp.where(2 * c.hp < c.cap, 20, 10)

    @book.on(P.POWER, S.SUIT, YINGYI)
    def yingyi(c, match):
        c.generic_amp += match * (40 + c.get("yingyi_amp"))

    @book.on(P.READY, S.TRAIT, PRECISION)
    def precision(c, match):
        adjusted = c.aim * 1.1 if book.openseer_extras else c.aim * 110 // 100
        c.aim = jnp.where(match, adjusted, c.aim)

    @book.on(P.POWER, S.TRAIT, HARD, ASSAULT, FOCUS, INSTANT_KO)
    def characteristics(c, match):
        c.trait_cut += 10 * (c.trait == HARD)
        c.trait_amp += 8 * (
            (c.trait == ASSAULT) & (c.category == 1) | (c.trait == FOCUS) & (c.category == 2)
        )
        c.instakill = c.chance(match & (c.trait == INSTANT_KO) & c.strike, 3)

    @book.on(P.RECEIVED, S.SUIT, CHENXI)
    def settlement(c, match):
        c.heal(match & foe(c.executed_attack), jnp.where(c.hp < c.cap // 2, 200, 100))

    @book.on(P.AFTER_USE, S.SUIT, CHENXI)
    def bonus(c, match):
        c.deal(match & c.executed_attack, c.chenxi_fixed)

    @book.on(P.END, S.SUIT, YINGYI)
    def grant(c, match):
        entry = match & (c.get("age") == 1) & (c.hp > 0)
        c.barrier += entry * jnp.minimum(300, 50 * ((c.cap - c.hp) * 10 // c.cap))
        c.set("yingyi_amp", entry, jnp.minimum(40, c.barrier // 50 * 10))
