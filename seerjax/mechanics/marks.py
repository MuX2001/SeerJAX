"""Party-wide marks and interactions with effects that clear entire PP slots."""

import jax.numpy as jnp

from ..engine.context import foe
from ..engine.program import Phase as P
from ..engine.program import Source as S

MARKS = ("metal_mark", "fire_mark", "wood_mark", "water_mark")


def active_marks(c):
    return jnp.stack([c.get(name) for name in MARKS], -1)


def clear_pp(c, slots):
    selected = slots & (c.pp > 0)
    c.grant("metal_mark", selected.any(-1) & c.has(2125), 5)
    sanctuary = c.get("sanctuary")
    c.grant("no_priority", foe(selected.any(-1) & (sanctuary > 0)), 2)
    floor = jnp.maximum(sanctuary, 5 * (c.get("metal_mark") > 0))
    c.pp = jnp.where(selected, jnp.minimum(c.pp, floor[:, None]), c.pp)


def register(book):
    # Marks age each turn, but are outside the set of dispellable turn effects.
    book.fields(*MARKS, team=True)

    @book.on(P.ENTER, S.SOUL, 2125)
    def enter(c, match):
        owner = match & c.entered
        c.grant("metal_mark", owner, 5)
        c.grant("fire_mark", owner, 5)
        c.grant("wood_mark", foe(owner), 5)
        c.grant("water_mark", foe(owner), 5)

    @book.on(P.RECEIVED)
    def blocked(c):
        c.grant("fire_mark", c.has(2125) & c.strike & (c.dealt == 0), 5)

    @book.on(P.POWER)
    def pierce(c):
        c.halve_reduction |= c.get("fire_mark") > 0

    @book.on(P.TICK)
    def tick(c):
        for name in MARKS:
            c.set(name, c.get(name) > 0, c.get(name) - 1)
