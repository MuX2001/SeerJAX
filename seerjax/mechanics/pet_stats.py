"""Batch the level-100 preset calculations on CUDA."""

import jax
import jax.numpy as jnp

from ..hardware import cuda_device

AH = (40, 30, 0, 30, 0, 0)
CHENXI = (60, 0, 0, 0, 0, 60)

NATURES = {
    "adamant": (0, 2),
    "naughty": (0, 3),
    "modest": (2, 0),
    "quiet": (2, 4),
    "jolly": (4, 2),
    "timid": (4, 0),
    "impish": (1, 2),
    "careful": (3, 2),
    "bold": (1, 0),
    "calm": (3, 0),
}
STATS = ("atk", "def", "spAtk", "spDef", "spd", "hp")
RACE = ("atk", "def", "sp_atk", "sp_def", "spd", "hp")
ADVANCED = {
    3407: (145, 132, 80, 132, 138, 163),
    3432: (143, 124, 80, 124, 139, 180),
    3507: (141, 112, 70, 112, 135, 170),
    3613: (80, 125, 140, 125, 135, 185),
    3711: (80, 118, 165, 118, 134, 175),
    3740: (80, 120, 153, 120, 135, 182),
    3886: (146, 125, 80, 125, 139, 175),
    4004: (151, 122, 80, 122, 140, 175),
    4125: (145, 125, 80, 125, 138, 177),
}
# Gear stat order is HP, Atk, Def, SpAtk, SpDef, Spd. Add each source exactly once.
SUITS = {"yingyi_caijue": (0, 60, 0, 60, 0, 80), "chenxi_zhixing": CHENXI}
TITLES = {"xingguang_zhilv": (40, 30, 30, 30, 30, 25)}
GOGGLES = {"rover_ah": AH}
CLAN = (30, 0, 0, 0, 0, 0)
ANNUAL = (10, 10, 10, 10, 10, 10)
RESISTANCE = {"麻痹": 5, "疲惫": 6, "害怕": 7, "睡眠": 8}


@jax.jit
def _totals(race, evs, nature, gear, marks, odd_hp):
    # Gear is HP-first. The preset and mintmark vectors are HP-last.
    equipment = jnp.roll(gear.sum(axis=1), -1, axis=1)
    extra = equipment + marks.sum(axis=1)
    columns = jnp.arange(6)
    factor = jnp.where(columns == nature[:, :1], 11, jnp.where(columns == nature[:, 1:], 9, 10))
    base = 2 * race + jnp.where(columns == 5, 141, 36)
    hp = base[:, 5] + evs[:, 5] // 4 + extra[:, 5]
    shift = odd_hp & (hp % 2 == 0)
    evs += shift[:, None] * jnp.array([0, 0, 0, 0, 4, -4], dtype=jnp.int32)
    return (base + evs // 4) * factor // 10 + extra, evs


def preset_stats(specs, pets, profiles, bonuses):
    """Pack the catalog fields and compute every preset in a single launch."""
    device = cuda_device()
    race, evs, nature, gear, marks, odd = [], [], [], [], [], []
    for spec in specs:
        key = str(spec["id"])
        base = pets[key]["stats"]
        race.append(ADVANCED.get(spec["id"], tuple(base[k] for k in RACE)))
        evs.append([spec["evs"].get(k, 0) for k in STATS])
        nature.append(NATURES[spec["natureId"]])
        try:
            gear.append(
                (
                    SUITS[spec["suit"]],
                    TITLES[spec["title"]],
                    GOGGLES[spec["goggles"]],
                    CLAN,
                    ANNUAL,
                )
            )
        except KeyError as exc:
            raise ValueError("unverified equipment or title") from exc
        marks.append([bonuses[str(i)] for i in spec["mintmarkIds"]])
        odd.append(profiles[key].get("odd_hp", False))

    return _totals(
        *(jnp.asarray(x, jnp.int32, device=device) for x in (race, evs, nature, gear, marks)),
        jnp.asarray(odd, bool, device=device),
    )


def resistance(spec):
    return {
        "fixedPct": 35,
        "percentPct": 35,
        "critPct": 35,
        "primary": RESISTANCE[spec["primaryRes"]],
        "secondary": RESISTANCE[spec["secondaryRes"]],
        "primaryPct": 55,
        "secondaryPct": 18,
        "otherPct": 5,
    }
