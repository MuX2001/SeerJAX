"""Static OpenSeer catalogs, policy-controlled warehouses and explicit lineups.

The battle program consumes the 36 external specification fields verbatim. The
views below use SeerJAX's zero-based skill vocabulary, with one empty row at
the end. No per-battle catalog construction is required.
"""

import json
from collections import Counter
from dataclasses import asdict, dataclass, replace
from functools import lru_cache

import jax
import jax.numpy as jnp

from .. import rules
from ..data import team_building
from ..engine import bp
from ..engine.battle import base_fields
from ..engine.program import RuleBook, Scenario
from ..engine.sampling import FixedTeams, Warehouse
from ..hardware import cuda_device
from . import catalog, gear
from .program import DEFAULT_OPTIONS

_TIERS = {"holy": "标准", "paid": "高配", "top": "顶配"}
_SUITS = {"chenxi_zhixing": "晨曦", "yingyi_caijue": "影翼"}


def _array(rows, dtype=jnp.int32):
    return jnp.asarray(rows, dtype=dtype, device=cuda_device())


@dataclass(frozen=True, eq=False)
class _Membership:
    """Generate the two selected rows of a relation matrix directly on CUDA."""

    ids: jax.Array

    def __getitem__(self, species):
        return self.ids[species][..., None] == self.ids


@dataclass(frozen=True, eq=False)
class DraftPool:
    """Only O(species) quota storage, even for the entire registered roster."""

    box: Warehouse
    cap: jax.Array
    group: _Membership
    excludes: _Membership
    wild: bool
    size = bp.TEAM
    draft = True


def _rules(ids, wild):
    unique = sorted(set(ids[0]) | set(ids[1]))
    if not unique or any(i not in catalog.PET_INDEX or not i for i in unique):
        raise ValueError("Warehouse candidates require registered, non-placeholder species")
    lookup = {mid: i for i, mid in enumerate(unique)}
    quotas = {}
    if not wild:
        for group, (cap, members) in catalog.POOLS.items():
            quotas.update({mid: (group, cap) for mid in members})
    groups, caps = zip(*(quotas.get(mid, (-1, bp.SIZE)) for mid in unique), strict=True)
    limits = dict(zip(groups, caps, strict=True))
    for seat, candidates in enumerate(ids):
        counts = Counter(groups[lookup[mid]] for mid in set(candidates))
        available = sum(min(n, limits[g]) for g, n in counts.items())
        if not candidates or (not wild and available < bp.MIN_SIZE):
            raise ValueError(f"Seat {seat + 1} cannot fill its minimum squad")
    return lookup, _array(caps), _Membership(_array(groups)), _Membership(jnp.arange(len(unique)))


def _pack(sides, outfits, enabled, wild):
    """Share the catalog rows when both seats use the same preset warehouse."""
    ids = [[catalog.pet_id(c["pet"]) for c in side] for side in sides]
    lookup, cap, group, excludes = _rules(ids, wild)
    k, width = max(map(len, ids)), max(map(len, outfits))
    specs, slots, species, tiers, suits = [], [], [], [], []
    offset = 0
    for seat, rows in enumerate(sides):
        suits_for_seat = outfits[seat]
        live = tuple(enabled[seat])
        if not any(live) or len(live) != len(suits_for_seat):
            raise ValueError(f"No available outfit for seat {seat + 1}")
        if seat and rows == sides[0] and suits_for_seat == outfits[0]:
            first = 0
        else:
            first = offset
            table = gear.loadouts(rows, suits_for_seat).reshape(-1, catalog.SPEC_N)
            specs.append(table)
            offset += table.shape[0]
        n, m = len(rows), len(live)
        indices = first + jnp.arange(n * m, dtype=jnp.int32).reshape(n, m)
        indices = jnp.where(_array(live, bool), indices, -1)
        slots.append(jnp.pad(indices, ((0, k - n), (0, width - m)), constant_values=-1))
        species.append([lookup[mid] for mid in ids[seat]] + [-1] * (k - n))
        tiers.append(
            [gear.TIERS.index(c.get("tier", gear.TIERS[0])) for c in rows] + [-1] * (k - n)
        )
        suits.append([*live, *([False] * (width - m))])
    box = Warehouse(jnp.stack(slots), _array(species), _array(tiers), _array(suits, bool))
    return DraftPool(box, cap, group, excludes, wild), jnp.concatenate(specs)


def _lookup(index):
    """One contiguous table includes negative stone and custom skill IDs."""
    low, high = min(index), max(index)
    rows = [0] * (high - low + 1)
    for external, internal in index.items():
        rows[external - low] = internal
    return _array(rows), low


def _resolve(table, low, ids):
    offsets = ids - low
    return jnp.where((offsets >= 0) & (offsets < table.size), table[offsets], 0)


def _relations():
    parts = catalog.type_parts()
    first, second = parts.T

    def member(element):
        return (element[:, None] == first) | (element[:, None] == second)

    same = (first[:, None] != 0) & member(first) & ((second[:, None] == 0) | member(second))
    return jnp.stack((catalog.type_chart(), jnp.where(same, 1.5, 1.0)), axis=-1)


def _moves():
    # External skill IDs, including stones, stay intact in column zero.
    skill = catalog.skill_table()[1:]
    rows = jnp.stack(
        (
            skill[:, 0],
            skill[:, 2],
            _array([1, 2, 4])[skill[:, 1]],
            skill[:, 3],
            skill[:, 7],
            skill[:, 4],
            skill[:, 5],
            skill[:, 6],
            skill[:, 8] * 625,
            jnp.ones_like(skill[:, 0]),
        ),
        axis=1,
    )
    return jnp.concatenate((rows, _array([[0, 0, 4, 0, 0, 0, 0, 0, 0, 0]])))


@jax.tree_util.register_static
@dataclass(frozen=True, eq=False, repr=False)
class ChoiceTable:
    """Shared per-seat candidate features outside replay and rollout buffers."""

    payload: jax.Array


@jax.tree_util.register_static
class FullScenario(Scenario):
    """Shared CUDA tables for the full battle program and the observation views."""

    full = True

    def __init__(
        self,
        specs,
        pool,
        *,
        engine,
        mode,
        item_count,
        pots,
        round_limit,
        inputs,
        options=DEFAULT_OPTIONS,
    ):
        from .program import load as load_program

        if not engine.openseer_extras:
            raise ValueError("The full catalog requires OpenSeer extras")
        if (
            mode not in ("ranked", "unlimited")
            or type(round_limit) is not int
            or not 1 <= round_limit <= 255
        ):
            raise ValueError("Invalid OpenSeer mode or round limit")
        self.mode = int(mode == "unlimited")
        self.specs = _array(specs)
        self.options = options
        self.program = load_program(options.packed())
        self.pet_index, self.pet_low = _lookup(catalog.PET_INDEX)
        self.skill_index, self.skill_low = _lookup(catalog.SKILL_INDEX)
        self.pet_rows = catalog.pet_table()
        self.pets = self.pet_indices(self.specs[:, 0])
        if not bool((self.pets > 0).all()):
            raise ValueError("Unknown or placeholder species in an OpenSeer lineup")
        moves = _moves()
        builds, resistances = self._builds(moves.shape[0] - 1)
        genders = _array([catalog.PETS[row[0]]["gender"] for row in catalog.PET_ROWS])
        kings = _array([row[0] in catalog.KINGS for row in catalog.PET_ROWS], bool)
        book = RuleBook(engine=engine)
        base_fields(book)
        book.fields(
            "stop_healing",
            "drain_no_heal",
            "guiling",
            "royal_suppress",
            "maze",
            "maze_end",
            "potion_lock",
            "potion_backlash",
            "qiong",
            "entry_buff",
            public=True,
        )
        book.public.update(("less_heal", "entries"))
        stock = rules.potion_config(engine, pool.size, item_count, pots)
        active = catalog.ACTIVE_EFFECTS
        effects = {row[0] for row in catalog.TABLES["uses"] if row[0] > 0}
        bindings = {row[0]: row[13] for row in catalog.PET_ROWS[1:]}
        meta = {
            "engine": engine.describe(),
            "full": True,
            "options": asdict(options),
            "round_limit": round_limit,
            "graph_sha256": {
                k: self.program.meta[k]["sha256"]
                for k in ("nodes", "targets", "branches", "constants")
            },
            "mode": mode,
            **stock,
            "bindings": bindings,
            "catalog_species": len(bindings),
            "awakened_bindings": {r[0]: r[14] for r in catalog.PET_ROWS[1:] if r[27]},
            "builds": builds.shape[0],
            "moves": moves.shape[0] - 1,
            "enabled_moves": moves.shape[0] - 1,
            "effects": len(effects),
            "unsupported": sorted(effects - active),
            "inputs": {
                **inputs,
                "catalog_revision": catalog.REVISION,
                "catalog_sha256": catalog.MANIFEST["sha256"],
            },
        }
        if pool.draft:
            box = pool.box
            species = [set(row) - {-1} for row in box.species.tolist()]
            caps = pool.cap.tolist()
            meta["warehouse_species"] = len(set.union(*species))
            meta["draft"] = {
                **bp.description(),
                "warehouse": (box.species >= 0).sum(-1).tolist(),
                "species": [len(seat) for seat in species],
                "eligible_species": [
                    sum(pool.wild or caps[i] > 0 for i in seat) for seat in species
                ],
                "suits": box.suits.tolist(),
                "action_count": box.action_count,
                "stop": box.action_count - 1,
            }
        super().__init__(
            book,
            pool,
            builds,
            moves,
            _relations(),
            (0, 0),
            round_limit,
            meta,
            move_index={r[0]: i for i, r in enumerate(catalog.SKILL_ROWS[1:])},
            max_hp=int(builds[:, 7].max()),
            elements=[t[0] for t in catalog.TYPES],
            items=None,
            **stock,
            resistances=resistances,
            genders=genders[self.pets],
            kings=kings[self.pets],
        )
        self.choices = ChoiceTable(bp.warehouse_features(self)) if pool.draft else None

    def pet_indices(self, ids):
        return _resolve(self.pet_index, self.pet_low, ids)

    def skill_indices(self, ids):
        return _resolve(self.skill_index, self.skill_low, ids)

    @staticmethod
    def public_moves(ids):
        """Opponent observations hide the three perfection bits of a move stone."""
        return jnp.where(ids < catalog.STONE0, ids + ((catalog.STONE0 - ids) & 7), ids)

    def _builds(self, empty):
        """Resolve the same default slots and awakened fallback as set_pet."""
        specs = self.specs
        pet = self.pet_rows[self.pets]
        awakened = (specs[:, 20] != 0) & (pet[:, 14] > 0) & (pet[:, 27] != 0)
        soul = jnp.where(awakened, pet[:, 14], pet[:, 13])
        defaults = jnp.where((awakened & (pet[:, 16] > 0))[:, None], pet[:, 16:22], pet[:, 2:8])
        stats = jnp.where(specs[:, 6:7] > 0, specs[:, 6:12], defaults)
        defaults = jnp.where((awakened & (pet[:, 22] > 0))[:, None], pet[:, 22:27], pet[:, 8:13])
        explicit = specs[:, 1:6]
        moves = self.skill_indices(explicit)
        if not bool(((explicit == 0) | (moves != 0)).all()):
            raise ValueError("Unknown OpenSeer skill in a lineup")
        moves = jnp.where((explicit != 0).any(-1, keepdims=True), moves, defaults)
        moves = jnp.where(moves != 0, moves - 1, empty)
        status = (specs[:, 28:30] & 255).clip(0, len(catalog.ST) - 1)
        rates = (specs[:, 28:30] >> 8).clip(0, 100)
        fixed, percent, crit, other = specs[:, (13, 14, 12, 17)].clip(0, 100).T
        resistances = jnp.column_stack((fixed, percent, crit, rates, other))
        rows = jnp.column_stack(
            (specs[:, 0], soul, specs[:, 21], specs[:, 18], status, pet[:, 1], stats, moves)
        )
        return rows, resistances


def from_specs(
    specs,
    *,
    engine=rules.OPENSEER,
    mode="ranked",
    item_count=None,
    pots=None,
    round_limit=49,
    options=DEFAULT_OPTIONS,
    inputs=None,
):
    """Use explicit [2, party size, 36] specifications without a draft."""
    rows = _array(specs)
    if rows.ndim != 3 or rows.shape[0] != 2 or not 1 <= rows.shape[1] <= 6 or rows.shape[2] != 36:
        raise ValueError("Expected [2, 1..6, 36] OpenSeer specifications")
    pool = FixedTeams(jnp.arange(2 * rows.shape[1], dtype=jnp.int32).reshape(2, -1))
    return FullScenario(
        rows.reshape(-1, catalog.SPEC_N),
        pool,
        engine=engine,
        mode=mode,
        item_count=item_count,
        pots=pots,
        round_limit=round_limit,
        options=options,
        inputs=inputs or {"pet_stats": {"source": "explicit"}},
    )


def _warehouse(
    sides,
    outfits,
    enabled,
    *,
    engine,
    mode,
    item_count,
    pots,
    round_limit,
    inputs,
    options=DEFAULT_OPTIONS,
):
    cuda_device()
    pool, specs = _pack(sides, outfits, enabled, mode == "unlimited")
    return FullScenario(
        specs,
        pool,
        engine=engine,
        mode=mode,
        item_count=item_count,
        pots=pots,
        round_limit=round_limit,
        options=options,
        inputs=inputs,
    )


def from_warehouse(
    candidates,
    candidates2=None,
    *,
    outfits=gear.META_SUITS,
    outfits2=None,
    engine=rules.OPENSEER,
    mode="ranked",
    item_count=None,
    pots=None,
    round_limit=49,
    options=DEFAULT_OPTIONS,
):
    """Compile custom private boxes of gear.loadouts records, with optional asymmetric gear."""
    left = list(candidates)
    sides = (left, left if candidates2 is None else list(candidates2))
    outfits = tuple(outfits)
    sets = (outfits, outfits if outfits2 is None else tuple(outfits2))
    enabled = tuple((True,) * len(row) for row in sets)
    return _warehouse(
        sides,
        sets,
        enabled,
        engine=engine,
        mode=mode,
        item_count=item_count,
        pots=pots,
        round_limit=round_limit,
        options=options,
        inputs={"pet_stats": {"source": "custom"}, "outfits": sets},
    )


def _configured_option(row):
    """Keep the supplied totals, moves, trait and resistances of a project kit."""
    mid = row["id"]
    pet = catalog.PETS[mid]
    advanced = bool(pet["soulmark_adv"] and row["soul"] == pet["soulmark_adv"])
    r = row["resistance"]
    return {
        "pet": mid,
        "adv": int(advanced),
        "skills": row["moveIds"],
        "stats": tuple(row["stats"][k] for k in ("hp", "atk", "def", "spAtk", "spDef", "spd")),
        "build": {
            "trait": row["trait"],
            "trait_lv": 5,
            "res": (r["critPct"], r["fixedPct"], r["percentPct"], 0, 0, r["otherPct"]),
            "status_res": {
                row["primaryRes"]: r["primaryPct"],
                row["secondaryRes"]: r["secondaryPct"],
            },
            "gems": {},
            "tz": 0,
        },
    }


def shared(library, *, engine=rules.OPENSEER):
    """Compile a constrained library without renumbering its public build IDs."""
    from ..pvp_6v6.scenario import _team_pool

    match = library.match
    if match.reserve != ((), ()):
        raise ValueError("The OpenSeer reserve is determined by the policy's squad")
    pool = _team_pool(library.pool, match, bp.TEAM, draft=True)
    # Project configuration orders the tiers from top to standard.
    tiers = _array([gear.TIERS.index(_TIERS[key]) for key in team_building.TIERS])
    idx = pool.box.tier
    box = replace(pool.box, tier=jnp.where(idx >= 0, tiers[idx], -1))
    pool = replace(pool, box=box)
    candidates, outfit_index, outfits = [], [], {}
    for i, row in enumerate(library.payload["fighters"]):
        if i != row["index"]:
            raise ValueError("Expected consecutive shared library indices")
        candidates.append(_configured_option(row))
        suit = gear.SUITS[team_building.SUITS[row["suit"]]]
        title = row["title"]
        if title == "xingguang_zhilv":
            title = gear.TITLES["星光之旅"]
        else:
            title = gear.TITLE_EXTERNAL[title]
        choice = (suit, title, "")
        outfit_index.append(outfits.setdefault(choice, len(outfits)))
    panels = gear.loadouts(candidates, tuple(outfits))
    specs = panels[jnp.arange(len(candidates)), _array(outfit_index)]
    return FullScenario(
        specs,
        pool,
        engine=engine,
        mode=match.mode,
        item_count=match.item_count,
        pots=match.pots,
        round_limit=49,
        inputs={**library.hashes, "shared_library": True, "outfits": tuple(outfits)},
    )


@lru_cache(maxsize=8)
def _preset(match, engine):
    # Every catalog species is available. Add tier alternatives to the
    # recommended roster and include every registered awakened form. A tier
    # override selects that tier across the entire seat's warehouse.
    configured = set(map(int, json.loads(team_building.BUILDS.read_bytes())["profiles"]))
    configured.update(map(int, json.loads(team_building.POTION_PETS.read_bytes())))
    if match.experimental_pets:
        configured.update(map(int, json.loads(team_building.EXPERIMENTAL.read_bytes())))
    opponents = (
        set(map(int, json.loads(team_building.SPARRING.read_bytes()))) if match.sparring else set()
    )
    configured.update(opponents)
    sides, enabled = [], []
    outfits = tuple(gear.META_SUITS)
    for seat in range(2):
        restricted = _TIERS[match.tiers[seat]] if match.tiers else None
        suit = _SUITS[match.suits[seat]] if match.suits else None
        enabled.append(tuple(suit is None or choice[0] == suit for choice in outfits))
        candidates = []
        for pet in catalog.PET_ROWS[1:]:
            mid = pet[0]
            if match.sparring and ((mid in opponents) != bool(seat)):
                continue
            tiers = gear.TIERS if mid in configured else gear.TIERS[:1]
            if restricted is not None:
                tiers = (restricted,)
            for adv in (0, 1) if pet[27] else (0,):
                for tier in tiers:
                    candidates.append({"pet": mid, "adv": adv, "tier": tier})
        sides.append(candidates)
    return _warehouse(
        sides,
        (outfits, outfits),
        enabled,
        engine=engine,
        mode=match.mode,
        item_count=match.item_count,
        pots=match.pots,
        round_limit=49,
        inputs={
            "pet_stats": {"source": "preset", "multi_tier_species": sorted(configured)},
            "outfits": outfits,
        },
    )


def load(match=None, *, engine=rules.OPENSEER):
    """Build two policy-controlled 6v6 warehouses from preset panels."""
    from ..pvp_6v6.library import Match

    match = Match() if match is None else match
    if not isinstance(match, Match):
        raise TypeError("Expected a pvp_6v6.Match")
    if match.leads is not None:
        raise ValueError("OpenSeer BP selects leads after bans and cannot use --leads")
    if match.reserve != ((), ()):
        raise ValueError("The OpenSeer reserve is determined by the policy's squad")
    if match.mode not in ("ranked", "unlimited"):
        raise ValueError("Expected ranked or unlimited mode")
    for choices, allowed in ((match.suits, _SUITS), (match.tiers, _TIERS)):
        if choices is not None and (
            not isinstance(choices, tuple)
            or len(choices) != 2
            or any(x not in allowed for x in choices)
        ):
            raise ValueError("Expected one valid configuration for each seat")
    return _preset(match, engine)
