"""Compile a 6v6 PvP scenario with preset pet stats."""

import functools

import jax
import jax.numpy as jnp

from .. import rules
from ..data.team_building import SUITS, TIERS
from ..engine import Build, Resistance, TeamPool, bp
from ..engine.sampling import Warehouse
from ..hardware import cuda_device
from ..mechanics import compile_pvp
from ..mechanics.equipment import SUIT_IDS, TRAIT_IDS
from .library import Library, Match


@jax.jit
def _constraints(weight, pools, caps, exclusive, probabilities, suit_weight, lead):
    present = (probabilities > 0).any(axis=(1, 3))
    weights = jnp.where(present & (caps > 0), weight, 0.0)
    group = (pools[:, None] == pools) & (pools >= 0)
    excludes = (exclusive[:, :, None] & exclusive[:, None, :]).any(axis=0)
    excludes |= jnp.eye(len(pools), dtype=bool)
    suit_weight = jnp.where((lead[:, None] < 0) | (weights[:, lead].T > 0), suit_weight, 0.0)
    return weights, group.astype(jnp.int32), excludes, suit_weight


def _warehouse(pool, ids, lookup, suit_slots, tiers, tier_weights):
    """Zip the same individual build across suit panels before packing CUDA tables."""

    def identity(row):
        # In particular, a variant that swaps the first two moves is a
        # distinct candidate, even though it has exactly the same stats.
        return {k: v for k, v in row.items() if k not in ("suit", "stats", "index")}

    rows = [[], []]
    for seat, slots in enumerate(suit_slots):
        for species, mid in enumerate(ids):
            if lookup[mid]["cap"] == 0 or lookup[mid]["weight"] <= 0:
                continue
            for tier, key in enumerate(tiers):
                if not tier_weights[seat][tier]:
                    continue
                panels = {
                    col: pool["options"].get((suit, key, mid), ())
                    for col, suit in enumerate(slots)
                    if suit is not None
                }
                first = next(iter(panels.values()), ())
                if any(len(p) != len(first) for p in panels.values()):
                    raise ValueError(f"Missing suit panel for species {mid}, tier {key}")
                for v, option in enumerate(first):
                    if option["weight"] <= 0:
                        continue
                    builds = [-1] * len(slots)
                    for col, panel in panels.items():
                        if identity(panel[v]) != identity(option):
                            raise ValueError(f"Inconsistent suit variants for species {mid}")
                        builds[col] = panel[v]["index"]
                    rows[seat].append((species, tier, builds))
        if not rows[seat]:
            raise ValueError(f"insufficient eligible pets in warehouse for seat {seat + 1}")

    # Stable local action indices. A smaller warehouse never inherits a
    # candidate from the larger warehouse when their masks share a width.
    k = max(map(len, rows))
    for side in rows:
        side.extend([(-1, -1, [-1] * len(suit_slots[0]))] * (k - len(side)))
    device = cuda_device()

    def column(i):
        return jnp.asarray([[r[i] for r in side] for side in rows], jnp.int32, device=device)

    enabled = [[s is not None for s in slots] for slots in suit_slots]
    return Warehouse(column(2), column(0), column(1), jnp.asarray(enabled, bool, device=device))


def _team_pool(pool, match, size, *, draft=False):
    """Pack variable-length configuration records once into dense device tables."""
    device = cuda_device()
    ids = sorted({i for _, _, i in pool["options"]})
    lookup = {r["id"]: r for r in pool["report"]["ranked"]}
    suits, tiers = list(SUITS), list(TIERS)

    def distribution(keys, weights, forced):
        if forced is None:
            return [[weights[k] for k in keys]] * 2
        return [[int(j == keys.index(choice)) for j in range(len(keys))] for choice in forced]

    suit_weights = distribution(suits, pool["suits"], match.suits)
    tier_weights = distribution(tiers, pool["tiers"], match.tiers)
    suit_slots = [
        [s if w else None for s, w in zip(suits, row, strict=True)] for row in suit_weights
    ]
    if match.sparring:
        # Each seat has a disjoint warehouse even when suits have the same name.
        empty = [0] * len(suits)
        suit_weights = [suit_weights[0] + empty, empty + suit_weights[1]]
        suits = suits + [("sparring", s) for s in suits]
        suit_slots[1] = [("sparring", s) if s else None for s in suit_slots[1]]

    leads = [-1, -1]
    if match.leads is not None:
        if draft:
            raise ValueError("OpenSeer BP selects leads after bans and cannot use --leads")
        for seat, species in enumerate(match.leads):
            if (
                type(species) is not int
                or species not in ids
                or not any(
                    w and (s, t, species) in pool["options"]
                    for s, w in zip(suits, suit_weights[seat], strict=True)
                    for t in tiers
                )
            ):
                raise ValueError(f"unavailable lead {species} for seat {seat + 1}")
            leads[seat] = ids.index(species)

    variants = max(map(len, pool["options"].values()))
    shape = (len(suits), len(tiers), len(ids), variants)
    slots = [pool["options"].get((s, t, i), ()) for s in suits for t in tiers for i in ids]

    def padded(field, dtype):
        rows = [[o[field] for o in opts] + [0] * (variants - len(opts)) for opts in slots]
        return jnp.asarray(rows, dtype, device=device).reshape(shape)

    options = padded("index", jnp.int32)
    probabilities = padded("weight", jnp.float32)
    caps = [lookup[i]["cap"] for i in ids]
    pools = [lookup[i]["pool"] for i in ids]
    # OpenSeer checks duplicates by species ID. Native also excludes paired forms.
    exclusive = () if draft else pool["report"]["exclusive_groups"]
    groups = [[i in g for i in ids] for g in exclusive]
    n = bp.SIZE if draft else size
    caps = jnp.asarray([n if c is None else c for c in caps], jnp.int32, device=device)
    lead = jnp.asarray(leads, jnp.int32, device=device)
    weights, group, excludes, suit_weight = _constraints(
        jnp.asarray([lookup[i]["weight"] for i in ids], jnp.float32, device=device),
        jnp.asarray([-1 if p is None else p for p in pools], jnp.int32, device=device),
        caps,
        jnp.asarray(groups, bool, device=device).reshape(len(groups), len(ids)),
        probabilities,
        jnp.asarray(suit_weights, jnp.float32, device=device),
        lead,
    )
    tier = jnp.asarray(tier_weights, jnp.float32, device=device)
    box = _warehouse(pool, ids, lookup, suit_slots, tiers, tier_weights) if draft else None
    return TeamPool(
        size,
        weights,
        group,
        caps,
        excludes,
        options,
        probabilities,
        suit_weight,
        tier,
        lead,
        box=box,
        wild=draft and match.mode == "unlimited",
    )


def compile_scenario(library, size=6, *, engine=rules.NATIVE):
    if engine.openseer_extras and size == bp.TEAM:
        from ..full.scenario import shared

        return shared(library, engine=engine)
    data = library.payload
    match = library.match
    extra_rules = ()
    with_potions = engine.openseer_extras and any(
        f["soul"] in (1597, 1954, 2127) for f in data["fighters"]
    )
    if match.sparring:
        from ..mechanics import sparring_skills, sparring_souls

        extra_rules = (
            sparring_souls.register,
            functools.partial(sparring_skills.register, potion_skills=with_potions),
        )
        data = {**data, "extra_elements": sparring_souls.EXTRA_ELEMENTS}
    if with_potions:
        from ..mechanics import potion_skills

        extra_rules += (potion_skills.register,)
    builds = []
    for f in data["fighters"]:
        mid = f["id"]
        resist = f["resistance"]
        builds.append(
            Build(
                species=mid,
                soul=f["soul"],
                suit=SUIT_IDS[f["suit"]],
                trait=TRAIT_IDS[f["characteristic"]],
                resistance=Resistance(
                    resist["primary"],
                    resist["secondary"],
                    resist["fixedPct"],
                    resist["percentPct"],
                    resist["critPct"],
                    resist["primaryPct"],
                    resist["secondaryPct"],
                    resist["otherPct"],
                ),
                element=data["elements"][mid],
                stats=tuple(f["stats"][k] for k in ("hp", "atk", "def", "spAtk", "spDef", "spd")),
                moves=tuple(f["moveIds"]),
            )
        )
    return compile_pvp(
        engine=engine,
        pool=_team_pool(library.pool, match, size, draft=engine.openseer and size == bp.TEAM),
        builds=builds,
        data=data,
        reserve=match.reserve,
        item_count=match.item_count,
        pots=match.pots,
        inputs=library.hashes,
        extra_rules=extra_rules,
    )


@functools.lru_cache(maxsize=16)
def _preset(match, engine):
    return compile_scenario(Library(match, engine=engine), engine=engine)


def load(match=None, *, engine=rules.NATIVE):
    """Compile preset teams once and reuse the scenario for CUDA resets."""
    if engine.openseer_extras:
        from ..full.scenario import load as full_load

        return full_load(match, engine=engine)
    return _preset(Match() if match is None else match, engine)
