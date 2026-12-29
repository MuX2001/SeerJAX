"""Per-seat entity observations and public turn history for entity networks."""

from typing import TYPE_CHECKING, NamedTuple

import jax.numpy as jnp
from jax import Array

from .engine import bp, potions
from .engine.actions import OPEN_COUNT, OPEN_SWITCH, SWITCH
from .engine.battle import decision_needed, legal_mask
from .engine.state import active_rows
from .hardware import cuda_device

if TYPE_CHECKING:
    from .full.scenario import ChoiceTable

HISTORY = 6
MAX_SLOTS = 6


def _potion_effects(scenario):
    if not scenario.engine.openseer_extras:
        return ()
    # Keep the public counters for soul and skill effects that change item healing.
    souls = set(scenario.metadata["bindings"].values())
    keys = ("stop_healing", "drain_no_heal", "guiling", "royal_suppress", "less_heal")
    if {1597, 1954, 2127} & souls or scenario.book.bindings.get(69):
        keys += ("maze", "maze_end", "potion_lock", "potion_backlash", "qiong")
    if 2090 in souls:
        keys += ("entry_buff", "entries")
    return tuple(k for k in keys if k in scenario.book.public)


def scene_width(scenario):
    width = 48 + (potions.OBSERVATION_WIDTH if scenario.book.openseer else 0)
    return (
        width + 2 * len(_potion_effects(scenario)) + (bp.SCENE_WIDTH if scenario.pool.draft else 0)
    )


def action_slot_width(scenario):
    """Only fixed combat and BP slots have a one-hot position."""
    return OPEN_COUNT if scenario.book.openseer else SWITCH + MAX_SLOTS


class History(NamedTuple):
    turns: Array
    ids: Array


class Choices(NamedTuple):
    """Seat coordinates follow the row through minibatches and replay sampling."""

    seat: Array
    table: "ChoiceTable"


class Entities(NamedTuple):
    scene: Array
    fighters: Array
    fighter_ids: Array
    actions: Array
    move_ids: Array
    history: Array
    history_ids: Array
    mask: Array
    need: Array
    choices: Choices | None = None

    @property
    def switch_slots(self):
        """Only actual party slots get a matching fighter embedding or graph edge."""
        first = OPEN_SWITCH if self.mask.shape[-1] >= OPEN_COUNT else SWITCH
        return slice(first, first + self.fighters.shape[-2] // 2)

    @property
    def action_tokens(self):
        """The warehouse is pooled before the entity mixer."""
        return min(OPEN_COUNT, self.mask.shape[-1])


def empty_history(batch):
    cuda_device()
    return History(
        jnp.zeros((batch, 2, HISTORY, 20), jnp.float32),
        jnp.zeros((batch, 2, HISTORY, 4), jnp.int32),
    )


def _both(x):
    """Side indexed rows become [own, opponent] for each seat."""
    return jnp.concatenate((x, x[::-1]), axis=-1)


def _species(s, ids):
    if getattr(s.scenario, "full", False):
        return s.scenario.pet_indices(ids)
    vocab = jnp.array(list(s.scenario.metadata["bindings"]), jnp.int32)
    return 1 + jnp.argmax(ids[..., None] == vocab, axis=-1)


def _caps(s):
    active = s.active[:, None] == jnp.arange(s.scenario.size)
    return active, s.stats[..., 0] + active * s.effect("bonus_hp")[:, None]


def record(history, before, after):
    """Append resolved public events only. A forced replacement is not a new turn."""
    _, caps = _caps(after)
    hp = active_rows(after.hp, after.active)
    cap = active_rows(caps, after.active)
    move, priority, received = after.last.T
    events = jnp.stack(
        (
            hp / 2000,
            cap / 2000,
            hp / jnp.maximum(cap, 1),
            hp > 0,
            before.active != after.active,
            move != 0,
            priority / 5,
            received / 1500,
            (after.status > 0).any(-1),
        ),
        axis=-1,
    )
    common = jnp.broadcast_to(jnp.array([1.0, after.round / after.scenario.round_limit]), (2, 2))
    turn = jnp.concatenate((common, _both(events)), axis=-1)
    species = _species(after, active_rows(after.ids, after.active))
    if getattr(after.scenario, "full", False):
        moves = after.scenario.skill_indices(move)
        public = after.scenario.skill_indices(after.scenario.public_moves(move))
    else:
        move_vocab = after.scenario.moves[:, 0]
        moves = jnp.where(move > 0, 1 + jnp.argmax(move[:, None] == move_vocab, axis=-1), 0)
        public = moves
    ids = jnp.stack((species, species[::-1], moves, public[::-1]), axis=-1)

    def append(old, row):
        new = jnp.concatenate((old[:, 1:], row[:, None]), axis=1)
        kept = jnp.where(after.round > before.round, new, old)
        return jnp.where(after.done, 0, kept)

    return History(append(history.turns, turn), append(history.ids, ids))


def _skills(s, rows):
    """Each owned move has 20 features, including its slot and live PP."""
    move = s.scenario.move(rows[..., 13:])
    kind = move[..., 1]
    own = rows[..., 6]
    foe = active_rows(own, s.active)[::-1]
    values = jnp.stack(
        (
            kind / len(s.scenario.element_index),
            move[..., 3] / 300,
            move[..., 4] / 5,
            move[..., 5] / 40,
            move[..., 6] / 100,
            move[..., 7],
            move[..., 8] / 10000,
            move[..., 9],
            s.pp / 40,
            s.pp / jnp.maximum(1, move[..., 5]),
            s.scenario.relations[kind, own[..., None], 1],
            s.scenario.relations[kind, foe[:, None, None], 0],
        ),
        axis=-1,
    )
    category = move[..., 2, None] == jnp.array([1, 2, 4])
    slots = jnp.broadcast_to(jnp.eye(5), (*s.pp.shape, 5))
    return jnp.concatenate((slots, category, values), axis=-1)


def observe(s, history):
    """Build entity tokens without revealing enemy reserves, gear, stats or moves."""
    cuda_device()
    size = s.scenario.size
    rows = s.rows
    species = _species(s, rows[..., 0])
    active, caps = _caps(s)
    ratio = s.hp / jnp.maximum(caps, 1)
    public = jnp.stack(
        (
            active,
            s.hp > 0,
            s.hp / 2000,
            caps / 2000,
            ratio,
            rows[..., 6] / len(s.scenario.element_index),
        ),
        axis=-1,
    )
    defenses = jnp.stack(
        (
            s.effect("guard") / 2000,
            s.effect("barrier") / 2000,
            s.effect("bonus_hp") / 2000,
            s.effect("age") / s.scenario.round_limit,
        ),
        axis=-1,
    )
    condition = jnp.concatenate((s.stages / 6, jnp.minimum(1, s.status / 4), defenses), axis=-1)
    field = jnp.where(active[..., None], condition[:, None], 0)
    exposed = jnp.concatenate((public, field), axis=-1)
    skills = _skills(s, rows)
    private = jnp.concatenate(
        (
            s.stats / 2000,
            s.scenario.resistances[s.team] / 100,
            rows[..., 1:6] / jnp.array([2500, 100, 100, 50, 50]),
            skills.reshape(2, size, -1),
        ),
        axis=-1,
    )
    flags = jnp.ones((2, size, 1))
    own = jnp.concatenate((flags, flags, exposed, private), axis=-1)
    other = jnp.concatenate(
        (jnp.zeros_like(flags), flags, exposed, jnp.zeros_like(private)), axis=-1
    )
    own = jnp.where(s.present[..., None], own, 0)
    fighters = jnp.concatenate((own, jnp.where(s.seen[..., None], other, 0)[::-1]), axis=1)
    fighter_ids = jnp.concatenate(
        (jnp.where(s.present, species, 0), jnp.where(s.seen, species, 0)[::-1]), axis=1
    )

    mask = legal_mask(s)
    count = s.scenario.action_count
    choices = None
    if s.draft is not None and getattr(s.scenario, "full", False):
        # The catalog belongs to the static scenario. Only the selected squad's
        # fitted panels and the fixed BP/combat options vary from row to row.
        choices = Choices(jnp.arange(2), s.scenario.choices)
        count = max(OPEN_COUNT, s.scenario.pool.box.suits.shape[1])
    width = action_slot_width(s.scenario)
    slots = jnp.broadcast_to(jnp.eye(count, width), (2, count, width))
    chosen = active_rows(skills, s.active)
    options = jnp.pad(chosen, ((0, 0), (0, count - 5), (0, 0)))
    if s.draft is not None:
        # Warehouse entries and suits are identified by their own features.
        # No candidate, including STOP, inherits the identity of a potion.
        fixed = (s.draft.stage >= bp.BAN) & (jnp.arange(count) < bp.SIZE)
        slots = jnp.where((~s.drafting | fixed)[None, :, None], slots, 0)
        draft = bp.action_features(s, width=count if choices is not None else None)
        options = jnp.where(s.drafting, draft, options)
    actions = jnp.concatenate((slots, mask[:, :count, None], options), axis=-1)
    moves = active_rows(rows, s.active)[:, 13:]
    move_ids = jnp.pad(
        jnp.where(moves < s.scenario.metadata["moves"], 1 + moves, 0), ((0, 0), (0, count - 5))
    )
    if s.draft is not None:
        move_ids = jnp.where(s.drafting, 0, move_ids)

    summary = jnp.stack(
        (
            jnp.full(2, s.round / s.scenario.round_limit),
            s.challenger == jnp.arange(2),
            s.pending,
            s.seen.mean(-1),
            (s.seen & (s.hp > 0)).mean(-1),
            (s.seen * ratio).mean(-1),
            s.active / size,
            active_rows(ratio, s.active),
            active_rows(caps, s.active) / 2000,
            (s.status > 0).any(-1),
            (s.status > 0).sum(-1) / 48,
        ),
        axis=-1,
    )
    scene = _both(
        jnp.concatenate(
            (summary, defenses, s.stages / 6, s.last / jnp.array([40000, 5, 1500])), axis=-1
        )
    )
    if getattr(s.scenario, "full", False):
        scene = scene.at[:, -3].set(s.scenario.public_moves(s.last[::-1, 0]) / 40000)
    if s.scenario.book.openseer:
        counters = _potion_effects(s.scenario)
        if counters:
            effects = jnp.stack([s.effect(k) for k in counters], -1)
            scene = jnp.concatenate((scene, _both(jnp.tanh(effects / 10))), axis=-1)
        # Potion observations already use seat-relative visibility rules.
        scene = jnp.concatenate((scene, potions.observe(s)), axis=-1)
    if s.draft is not None:
        scene = bp.add_scene(s, scene)
    need = decision_needed(s, mask)
    return Entities(
        scene,
        fighters,
        fighter_ids,
        actions,
        move_ids,
        history.turns,
        history.ids,
        mask,
        need,
        choices,
    )
