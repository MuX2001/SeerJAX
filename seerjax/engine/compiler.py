"""Compile public skill records and equipped builds into static, validated JAX inputs."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import NamedTuple

import jax.numpy as jnp

from .. import rules
from ..data import species
from ..hardware import cuda_device
from . import bp
from .battle import base_fields
from .program import RuleBook, Scenario, Source
from .sampling import FixedTeams, TeamPool


class Resistance(NamedTuple):
    """Status identities and per-channel percentages from the pet's build."""

    primary: int
    secondary: int
    fixed_pct: int = 0
    percent_pct: int = 0
    crit_pct: int = 0
    primary_pct: int = 0
    secondary_pct: int = 0
    other_pct: int = 0


@dataclass(frozen=True)
class Build:
    species: int
    soul: int | None
    suit: int
    trait: int | None
    resistance: Resistance
    element: int
    stats: tuple[int, ...]  # HP, Atk, Def, SpAtk, SpDef, Spd
    moves: tuple[int, ...]  # one to five external IDs, in slot order
    gender: int | None = None
    king: bool | None = None


def compile_scenario(
    *,
    pool: TeamPool | FixedTeams,
    builds: Iterable[Build],
    moves,
    elements,
    relations,
    registrations: Iterable[Callable[[RuleBook], None]],
    reserve=(0, 0),
    round_limit=49,
    items=None,
    item_count=None,
    pots=None,
    inputs=None,
    engine=rules.NATIVE,
) -> Scenario:
    """Visit each rule pack once, then bind IDs. The compiler never samples a battle."""
    device = cuda_device()
    book = RuleBook(engine=engine)
    base_fields(book)
    for register in registrations:
        register(book)
    elements = tuple(elements)
    kinds = {element: i for i, element in enumerate(elements)}
    relations = jnp.asarray(relations, jnp.float32, device=device)
    if len(kinds) != len(elements) or relations.shape != (len(kinds), len(kinds), 2):
        raise ValueError("Expected a unique element table with [move, fighter, effectiveness/STAB]")
    if not (jnp.isfinite(relations) & (relations >= 0)).all():
        raise ValueError("Invalid type multipliers")
    stock = rules.potion_config(engine, pool.size, item_count, pots)
    if book.openseer:
        if items is not None:
            raise ValueError("OpenSeer potion amounts are determined by the pots setting")
    else:
        items = (250, 20) if items is None else tuple(items)
        if len(items) != 2 or min(items) < 0:
            raise ValueError("Invalid HP/PP recovery amounts")
    if len(reserve) != 2 or min(reserve) < 0 or round_limit < 1:
        raise ValueError("Invalid reserve or round limit")
    moves = tuple(moves)
    indices = {m["id"]: i for i, m in enumerate(moves)}
    if len(indices) != len(moves) or any(i <= 0 for i in indices):
        raise ValueError("Expected unique positive move IDs")
    missing = book.bind_moves(moves)
    skills = []
    for m in moves:
        if m["category"] not in (1, 2, 4) or m["max_pp"] < 0 or m["type"] not in kinds:
            raise ValueError(f"Invalid move {m['id']}")
        crit = m.get("crit_rate")
        skills.append(
            [
                m["id"],
                kinds[m["type"]],
                m["category"],
                m["power"],
                m["priority"],
                m["max_pp"],
                m["accuracy"],
                int(m["must_hit"]),
                round((6.25 if crit is None else crit) * 100),
                int(m["id"] not in missing),
            ]
        )
    rows = []
    resistances = []
    genders = []
    kings = []
    bindings = {}
    traits = set()
    empty_slot = len(skills)
    for f in builds:
        if len(f.stats) != 6 or min(f.stats) < 1 or not 1 <= len(f.moves) <= 5:
            raise ValueError(f"Invalid build for {f.species}")
        if not isinstance(f.resistance, Resistance) or any(
            not 0 <= p <= 100 for p in f.resistance[2:]
        ):
            raise ValueError(f"Invalid resistance for {f.species}")
        resistances.append(f.resistance[2:])
        if f.gender not in (None, 0, 1, 2):
            raise ValueError(f"Invalid gender for {f.species}")
        genders.append(species.gender(f.species) if f.gender is None else f.gender)
        kings.append(f.species in species.KINGS if f.king is None else f.king)
        if f.element not in kinds or not set(f.moves) <= indices.keys():
            raise ValueError(f"Missing element or move for {f.species}")
        if all(i in missing for i in f.moves):
            raise ValueError(f"No executable skill for {f.species}")
        if bindings.setdefault(f.species, f.soul) != f.soul:
            raise ValueError(f"Conflicting soul bindings for {f.species}")
        if f.trait is not None:
            traits.add(f.trait)
        if len(f.moves) < 5 and len(skills) == empty_slot:
            # The same disabled, zero-PP row fills every unused slot.
            skills.append([0, 0, 4, 0, 0, 0, 0, 0, 0, 0])
        rows.append(
            [
                f.species,
                -1 if f.soul is None else f.soul,
                f.suit,
                -1 if f.trait is None else f.trait,
                f.resistance.primary,
                f.resistance.secondary,
                kinds[f.element],
                *f.stats,
                *[indices[i] for i in f.moves],
                *[empty_slot] * (5 - len(f.moves)),
            ]
        )
    if not rows or not ((pool.options >= 0) & (pool.options < len(rows))).all():
        raise ValueError("Team pool refers to an unknown build")
    book.bind_source(Source.SOUL, (x for x in bindings.values() if x is not None))
    book.bind_source(Source.SUIT, {b[2] for b in rows})
    book.bind_source(Source.TRAIT, traits)
    meta = {
        "engine": engine.describe(),
        **stock,
        "bindings": bindings,
        "unsupported": missing,
        "enabled_moves": len(moves) - len(missing),
        "moves": len(moves),
        "builds": len(rows),
        "effects": len({i for m in moves for i, _ in m["effects"]}),
        "inputs": inputs or {},
    }
    if engine.openseer_extras and 1888 in bindings.values():
        meta["inactive_souls"] = {1888: "No executable OpenSeer IR actions"}
    if pool.draft:
        if not engine.openseer or pool.size != bp.TEAM:
            raise ValueError("BP requires an OpenSeer 6v6 scenario")
        box = pool.box
        meta["draft"] = {
            **bp.description(),
            "warehouse": (box.species >= 0).sum(-1).tolist(),
            "suits": box.suits.tolist(),
            "action_count": box.action_count,
            "stop": box.action_count - 1,
        }
    return Scenario(
        book,
        pool,
        jnp.asarray(rows, jnp.int32, device=device),
        jnp.asarray(skills, jnp.int32, device=device),
        relations,
        tuple(reserve),
        round_limit,
        meta,
        move_index=indices,
        max_hp=max(row[7] for row in rows),
        elements=elements,
        items=items,
        item_count=stock.get("item_count"),
        pots=stock.get("pots"),
        resistances=jnp.asarray(resistances, jnp.int32, device=device),
        genders=jnp.asarray(genders, jnp.int32, device=device),
        kings=jnp.asarray(kings, jnp.bool_, device=device),
    )
