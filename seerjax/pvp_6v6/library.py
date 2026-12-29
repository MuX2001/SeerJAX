"""Compile the locked public data and the weighted 6v6 pool, offline."""

import json
from dataclasses import dataclass

from .. import rules
from ..data import catalog, effect_catalog, public_rules, team_building

FIFTH_CHAIN = tuple(range(13739, 13745))
# 圣光莫妮卡 can select her zero-PP fifth while 宁界之律 is active.
ZERO_PP_MOVES = {37460, *FIFTH_CHAIN, 38319}
# These exact snapshot rows have trailing data on a zero-width effect.
TRAILING_ARGS = {
    (38275, "d3ec5c04", 1963): [1],
    (38541, "e5337815", 1156): [3],
    (36391, "f88eb61a", 1767): [3, 37],
}


@dataclass(frozen=True)
class Match:
    """Preset 6v6 teams with optional suit, tier and lead choices for each side."""

    leads: tuple[int, int] | None = None
    suits: tuple[str, str] | None = None
    tiers: tuple[str, str] | None = None
    reserve: tuple[tuple[int, ...], tuple[int, ...]] = ((), ())
    experimental_pets: bool = False
    sparring: bool = False
    mode: str = "ranked"
    item_count: int | None = None
    pots: int | None = None


def compile_library(pool):
    lib = effect_catalog.load()
    pub = public_rules.load_public()
    pets = catalog.load_pets(lib["catalog"])
    if pool["report"]["catalog_sha256"] != lib["catalog"]:
        raise ValueError("pet pool and effects must use the same catalog")
    bindings = effect_catalog.bindings(pool)
    if any(bindings.get(k) != b for k, b in lib["pets"].items()):
        raise ValueError("player loadouts differ from pinned skill or soul bindings")
    extra = pool["supplemental_hashes"]
    if set(bindings) - set(lib["pets"]) != set(map(str, extra)):
        raise ValueError("unknown supplemental kits")
    if any(pub["skills"][k] != dict(m, id=int(k)) for k, m in lib["skills"].items()):
        raise ValueError("incompatible skill snapshots")
    souls = {b["soul"]: int(k) for k, b in bindings.items()}
    icons = [icon for icon in public_rules.load_souls() if icon["Id"] in souls]
    hashes = {int(k): s["hash"] for k, s in lib["souls"].items()}
    hashes.update({bindings[str(mid)]["soul"]: digest for mid, digest in extra.items()})
    if (
        len(souls) != len(bindings)
        or len(icons) != len(bindings)
        or any(souls[i["Id"]] not in i["petId"] or i["hash"] != hashes[i["Id"]] for i in icons)
    ):
        raise ValueError("inconsistent soul version or owner")
    # Validate the complete pinned definitions above, then compile just the playable pool.
    fighters = []
    for variants in pool["options"].values():
        for option in variants:
            option["index"] = len(fighters)
            fighters.append(option)
    required = {mid for fighter in fighters for mid in fighter["moveIds"]}
    if 37460 in required:
        required.update(FIFTH_CHAIN)
    moves = [pub["skills"][str(i)] for i in sorted(required)]
    for m in moves:
        if m.get("unsupported") or (m["max_pp"] == 0 and m["id"] not in ZERO_PP_MOVES):
            raise ValueError("unavailable move or unexpected zero PP")
        for eid, args in m["effects"]:
            width = pub["widths"][str(eid)]
            if len(args) != width and not (
                width == 0
                and m["effects"][-1] == [eid, args]
                and TRAILING_ARGS.get((m["id"], m["hash"], eid)) == args
            ):
                raise ValueError(f"unresolved effect shape {eid}")
    return {
        "types": pub["types"],
        "relations": pub["relations"],
        "moves": moves,
        "elements": {f["id"]: pets[str(f["id"])]["type"] for f in fighters},
        "fighters": fighters,
    }


class Library:
    def __init__(self, match=None, *, engine=rules.NATIVE):
        self.match = Match() if match is None else match
        m = self.match
        if (
            not isinstance(m, Match)
            or type(m.experimental_pets) is not bool
            or type(m.sparring) is not bool
        ):
            raise TypeError("expected a pvp_6v6.Match")
        for override in (m.leads, m.suits, m.tiers):
            if override is not None and (not isinstance(override, tuple) or len(override) != 2):
                raise ValueError("expected a configuration for both seats")

        self.pool = team_building.prepare(
            mode=m.mode,
            experimental_pets=m.experimental_pets,
            potion_pets=engine.openseer_extras,
            warehouse=engine.openseer,
            sparring=m.sparring,
        )
        self.payload = compile_library(self.pool)
        self.hashes = {
            "pool": self.pool["version"],
            "pet_stats": self.pool["pet_stats"],
            **json.loads(effect_catalog.LOCK.read_bytes()),
        }
