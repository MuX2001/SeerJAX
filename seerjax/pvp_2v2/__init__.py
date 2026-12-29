"""Fixed double-Chenxi teams."""

import json
from dataclasses import dataclass
from functools import lru_cache

import jax.numpy as jnp

from .. import rules
from ..data.paths import ROOT
from ..engine import Build, FixedTeams, Resistance
from ..hardware import cuda_device
from ..mechanics import compile_pvp
from ..mechanics.equipment import CHENXI
from ..mechanics.souls import BROTHERS

# HP, Atk, Def, SpAtk, SpDef, Spd in species order.
TOTALS = (
    (486, 229, 253, 252, 239, 269),
    (482, 287, 177, 147, 147, 297),
    (528, 256, 291, 213, 228, 205),
    (515, 283, 205, 171, 175, 324),
)

SPECIES = (32, 12, 3, 12)
ELEMENTS = {32: 2, 12: 4, 3: 1}
KITS = (
    (20001, 10005, 20035, 10001),
    (10001, 20002, 10008, 10009),
    (10002, 20001, 10001, 10003),
    (10001, 20002, 10008, 10009),
)


@dataclass(frozen=True)
class Match:
    """Opening leads and the distinct, contributing species in each standby bag."""

    leads: tuple[int, int] = (32, 3)
    reserve: tuple[tuple[int, ...], tuple[int, ...]] = ((2512, 2520), BROTHERS)
    item_count: int | None = None
    pots: int | None = None


@lru_cache(maxsize=16)
def _compile(match, engine):
    a, b = match.leads
    teams = ((0, 1) if a == 32 else (1, 0), (2, 3) if b == 3 else (3, 2))
    data = json.loads((ROOT / "config/pvp-2v2.json").read_bytes())
    data["elements"] = ELEMENTS
    builds = [
        Build(
            species=species,
            soul=None,
            suit=CHENXI,
            trait=None,
            resistance=Resistance(0, 0),
            element=ELEMENTS[species],
            stats=totals,
            moves=kit,
        )
        for species, totals, kit in zip(SPECIES, TOTALS, KITS, strict=True)
    ]
    return compile_pvp(
        engine=engine,
        pool=FixedTeams(jnp.asarray(teams, jnp.int32, device=cuda_device())),
        builds=builds,
        data=data,
        reserve=match.reserve,
        items=None if engine.openseer else (0, 0),
        item_count=match.item_count,
        pots=match.pots,
        inputs={"pet_stats": "preset"},
    )


def load(match=None, *, engine=rules.NATIVE):
    match = Match() if match is None else match
    if not isinstance(match, Match):
        raise TypeError("expected a pvp_2v2.Match")
    if match.leads not in ((32, 3), (12, 12), (12, 3)) or any(
        type(pid) is not int for pid in match.leads
    ):
        raise ValueError("unsupported starting pair")
    return _compile(match, engine)
