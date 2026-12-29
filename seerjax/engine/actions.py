"""Action indices fixed at scenario compilation, matching the configured engine."""

# The native action head is five skills, two items, then one switch per slot.
HEAL, RESTORE, SWITCH = 5, 6, 7

# OpenSeer 9417bbca, seer.h. Keep all six switch positions even in smaller
# formats. Retreat is reserved and disabled for self-play.
OPEN_SWITCH = 5
PASS = 11
ITEM = 12
XIU, LEI, LONG = ITEM, ITEM + 1, ITEM + 2
FLEE = 15
HEAL_OPEN, RESTORE_OPEN = 16, 17
OPEN_COUNT = 18


def is_switch(scenario, indices):
    start = scenario.switch_start
    return (indices >= start) & (indices < start + scenario.size)
