"""Compile rule handlers by event and source. Registration runs at Python trace time."""

from collections import defaultdict
from enum import Enum, auto
from types import MappingProxyType
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .. import rules
from . import actions


class Phase(Enum):
    MASK = auto()
    OPEN = auto()
    LEAVE = auto()
    ENTER = auto()
    SELECT = auto()
    START = auto()
    PRIORITY = auto()
    PHASE = auto()
    READY = auto()
    BEFORE_USE = auto()
    SKILL_EFFECT = auto()
    POWER = auto()
    DAMAGE = auto()
    HIT = auto()
    RECEIVED = auto()
    AFTER_USE = auto()
    LETHAL = auto()
    BATTLE_END = auto()
    END = auto()
    TICK = auto()
    JUDGE = auto()


class Source(Enum):
    MOVE = auto()
    EFFECT = auto()
    SOUL = auto()
    SUIT = auto()
    TRAIT = auto()
    SYSTEM = auto()


class Handler(NamedTuple):
    source: Source
    identifiers: tuple
    fn: object


class RuleBook:
    """Hook order is deterministic. A missing hook is never a generic attack."""

    def __init__(self, *, engine=rules.NATIVE):
        self.engine = engine
        self.openseer = engine.openseer
        self.openseer_extras = engine.openseer_extras
        self.draw = rules.open_draw if self.openseer_extras else rules.draw
        self.hooks = defaultdict(list)
        self.supported = defaultdict(set)
        self.team = set()
        self.slots = {}
        self.durations = set()
        self.persistent = set()
        self.public = set()
        self.frozen = False
        self.bound = False
        self.bindings = defaultdict(list)

    def fields(self, *names, timed=False, persistent=False, public=False, team=False):
        if self.frozen or self.bound:
            raise RuntimeError("compiled rule book")
        if persistent and (team or timed):
            raise ValueError(
                "Persistent fields describe individual fighters, without an active timer"
            )
        for name in names:
            if name in self.slots:
                raise ValueError(f"duplicate effect state {name}")
            self.slots[name] = len(self.slots)
            if timed:
                self.durations.add(name)
            if persistent:
                self.persistent.add(name)
            if team:
                self.team.add(name)
            if public:
                self.public.add(name)

    def on(self, phase, source=Source.SYSTEM, *ids):
        def register(fn):
            if (
                self.frozen
                or self.bound
                or not isinstance(phase, Phase)
                or not isinstance(source, Source)
            ):
                raise ValueError("invalid registration")
            if not ids and source != Source.SYSTEM:
                raise ValueError("unbound hook")
            self.supported[source].update(ids)
            self.hooks[phase].append(Handler(source, tuple(ids), fn))
            return fn

        return register

    def bind_moves(self, moves):
        """Bind effect instances to their original arguments. Unknown effects disable a slot."""
        if self.frozen or self.bound:
            raise ValueError("Move table already bound")
        self.bound = True
        missing = {}
        for m in moves:
            keys = [eid for eid, _ in m["effects"]]
            if len(set(keys)) != len(keys):
                raise ValueError(f"repeated skill effect on {m['id']}")
            unsupported = set(keys) - self.supported[Source.EFFECT]
            if unsupported:
                missing[m["id"]] = sorted(unsupported)
                continue
            self.supported[Source.MOVE].add(m["id"])
            for eid, args in m["effects"]:
                self.bindings[eid].append((m["id"], tuple(args)))
        return missing

    def effect(self, move, eid):
        test = jnp.zeros_like(move, dtype=bool)
        for mid, _ in self.bindings.get(eid, ()):
            test |= move == mid
        return test

    def argument(self, move, eid, index):
        value = jnp.zeros_like(move)
        for mid, args in self.bindings.get(eid, ()):
            value = jnp.where(move == mid, args[index], value)
        return value

    def bind_source(self, source, ids):
        """Keep registered handlers reachable from at least one compiled build."""
        if self.frozen or not self.bound:
            raise RuntimeError("bind sources after moves and before freezing")
        ids = set(ids)
        missing = ids - self.supported[source]
        if missing:
            raise ValueError(f"unregistered {source.name} bindings {sorted(missing)}")

        for phase, handlers in self.hooks.items():
            self.hooks[phase] = [
                h for h in handlers if h.source != source or not ids.isdisjoint(h.identifiers)
            ]

    def emit(self, phase, ctx):
        # This loop is unrolled once when staging the kernel. At runtime only
        # predicates and array operations exist, including heterogeneous batches.
        for source, ids, fn in self.hooks.get(phase, ()):
            if source == Source.EFFECT:
                if any(self.bindings.get(k) for k in ids):
                    fn(ctx)
            elif source == Source.SYSTEM:
                fn(ctx)
            else:
                selector = ctx.selector(source)
                mask = selector == ids[0]
                for ident in ids[1:]:
                    mask = mask | (selector == ident)
                fn(ctx, mask)

    def freeze(self):
        self.frozen = True
        self.hooks = MappingProxyType({phase: tuple(hooks) for phase, hooks in self.hooks.items()})
        self.bindings = MappingProxyType({key: tuple(rows) for key, rows in self.bindings.items()})
        self.slots = MappingProxyType(self.slots)
        self.team = frozenset(self.team)
        self.public = frozenset(self.public)
        self.supported = MappingProxyType(
            {key: frozenset(vals) for key, vals in self.supported.items()}
        )
        self.durations = tuple(sorted(self.durations))
        self.persistent = tuple(sorted(self.persistent))
        return self


@jax.tree_util.register_static
class Scenario:
    """Immutable, shared tables are constants in compiled code, never per-lane leaves."""

    full = False

    def __init__(
        self,
        book,
        pool,
        builds,
        moves,
        relations,
        reserve,
        round_limit,
        metadata,
        *,
        move_index,
        max_hp,
        elements,
        items,
        item_count,
        pots,
        resistances,
        genders,
        kings,
    ):
        self.book = book.freeze()
        self.engine = book.engine
        self.pool = pool
        self.builds = builds
        self.moves = moves
        self.resistances = resistances
        self.genders = genders
        self.kings = kings
        self.items = items
        self.item_count = item_count
        self.pots = pots
        self.move_index = MappingProxyType(move_index)
        self.max_hp = max_hp
        self.element_index = {kind: i for i, kind in enumerate(elements)}
        self.relations = relations
        self.reserve = reserve
        self.round_limit = round_limit
        self.metadata = metadata
        self.size = pool.size
        self.switch_start = actions.OPEN_SWITCH if book.openseer else actions.SWITCH
        self.action_count = actions.OPEN_COUNT if book.openseer else actions.SWITCH + self.size
        if pool.draft:
            self.action_count = pool.box.action_count

    def build(self, indices):
        rows = self.builds[indices]
        if self.pool.draft:
            # Empty party slots must have no species, soul, trait or base stats.
            rows = jnp.where((jnp.asarray(indices) >= 0)[..., None], rows, 0)
        return rows

    def move(self, indices):
        return self.moves[indices]
