"""OpenSeer 9417bbca item inventory, selection, settlement and visible information."""

import jax.numpy as jnp

from .. import rules
from ..hardware import cuda_device
from .actions import HEAL_OPEN, ITEM, RESTORE_OPEN
from .context import choose, foe

# The first six columns use OpenSeer's item offsets. Offset 3 is reserved
# for retreat in the action layout and never represents a consumable.
XIU, LEI, LONG = range(3)
HP, PP = HEAL_OPEN - ITEM, RESTORE_OPEN - ITEM
HP_DOSE, PP_DOSE, SEEN, USES, USED = range(6, 11)
OBSERVATION_WIDTH = 14


def stock(rng, scenario):
    """Allocate one side's stock at a time, in seat order (core.cpp:924–930)."""
    cuda_device()
    count = scenario.item_count
    ordinary = 99 if count and scenario.pots else 0
    if not count or scenario.pots != 2:
        row = jnp.array([count, count, count, 0, ordinary, ordinary, 250, 20, 0, 0, 0], jnp.int32)
        return rng, jnp.broadcast_to(row, (2, row.size))

    draw = scenario.book.draw
    rows = []
    for _ in range(2):
        rng, hp_word = draw(rng)
        rng, pp_word = draw(rng)
        r, q = rules.bounded(hp_word, 100), rules.bounded(pp_word, 100)
        # Dose and availability share a draw. Only a small HP stock costs
        # a third draw, immediately before the next seat's inventory.
        limited = r % 10 == 8
        next_rng, quantity_word = draw(rng)
        rng = jnp.where(limited, next_rng, rng)
        hp_qty = jnp.where(limited, 1 + rules.bounded(quantity_word, 5), 99)
        hp_qty = jnp.where(r % 10 == 9, 0, hp_qty)
        pp_qty = jnp.where(q % 20 == 19, 0, 99)
        hp_dose = jnp.where(r < 3, 150, jnp.where(r < 8, 200, jnp.where(r < 98, 250, 300)))
        pp_dose = jnp.where(q < 5, 5, jnp.where(q < 15, 10, 20))
        rows.append(
            jnp.array(
                [count, count, count, 0, hp_qty, pp_qty, hp_dose, pp_dose, 0, 0, 0], jnp.int32
            )
        )
    return rng, jnp.stack(rows)


def mask(c):
    """Recommended item choices. Keep all stocked specials when ordinary stock is out."""
    from ..mechanics.conditions import CLIENT_TO_ENGINE

    bag = c.s.potions
    hp, pp = bag[:, HP] > 0, bag[:, PP] > 0
    dose = jnp.where(hp, bag[:, HP_DOSE], 0)
    missing = jnp.maximum(c.cap - c.hp, 0)
    normal = (dose > 0) | pp
    # Resistance alone is ignored for the choice even though cure clears it.
    curable = jnp.arange(c.status.shape[-1]) != CLIENT_TO_ENGINE[21]
    cure = ((c.status > 0) & curable).any(-1)
    xiu = cure | ~normal | (dose < jnp.minimum(missing, 170))
    lei = ~normal | (dose < jnp.minimum(missing, 330))
    depleted = ((c.kit[:, :, 0] != 0) & (c.pp < c.maximum)).any(-1)
    long = (c.stage < 0).any(-1) | ~normal | (depleted & ~(pp & (bag[:, PP_DOSE] >= 5)))
    return (bag[:, :6] > 0) & jnp.stack((xiu, lei, long, c.off, hp, pp), -1)


def can(s, actions):
    """A submitted special may be wasteful but stocked (core.cpp:915)."""
    selected = actions[:, None] == ITEM + jnp.arange(3)
    return (selected & (s.potions[:, :3] > 0)).any(-1)


def apply(c, actions):
    """Resolve both submitted items after switches, before initiative (core.cpp:850)."""
    bag = c.s.potions
    spent = (actions[:, None] == ITEM + jnp.arange(6)) & (bag[:, :6] > 0)
    xiu, lei, long, _, hp, pp = spent.T
    c.status = choose(xiu, 0, c.status)
    cleanse = long
    if "lock_down" in c.rules.book.slots:
        cleanse &= c.get("lock_down") == 0
    c.stage = choose(cleanse, jnp.maximum(0, c.stage), c.stage)
    c.restore(long | pp, jnp.where(long, 5, jnp.minimum(98, bag[:, PP_DOSE])))

    # H_HEAL_IN sees the nominal amount, even when healed HP would be
    # capped, amplified by 星赎 or blocked. 修 has already cured its user.
    amount = jnp.where(xiu, 170, jnp.where(lei, 330, bag[:, HP_DOSE]))
    c.heal(xiu | lei | hp, amount, potion=True)

    # The opponent observes the nominal ordinary HP dose, even at full HP.
    seen = jnp.where(hp, bag[:, HP_DOSE], bag[:, SEEN])
    uses = jnp.minimum(250, bag[:, USES] + hp)
    info = jnp.stack((seen, uses, spent.any(-1)), -1)
    updated = jnp.concatenate((bag[:, :6] - spent, bag[:, HP_DOSE:SEEN], info), -1)
    c.s = c.s._replace(potions=updated)


def observe(s):
    """Per-seat potion fields in the order of capi.cpp:119–122, excluding suit counters."""
    bag = s.potions
    public = jnp.concatenate((bag[:, :3] / 5, bag[:, USED : USED + 1]), -1)
    hp, pp = bag[:, HP] > 0, bag[:, PP] > 0
    doses = jnp.stack(
        (
            hp,
            jnp.where(hp, bag[:, HP_DOSE] / 300, 0),
            pp,
            jnp.where(pp, bag[:, PP_DOSE] / 20, 0),
            foe(bag[:, SEEN]) / 300,
            jnp.minimum(10, foe(bag[:, USES])) / 10,
        ),
        -1,
    )
    return jnp.concatenate((public, foe(public), doses), -1)
