"""Private warehouse and gear choices followed by simultaneous OpenSeer BP.

A candidate is one complete build before the team suit is applied. Its slot
is local to a seat. Only selected species become public, starting at BAN.
"""

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from ..hardware import cuda_device

SQUAD, SUIT, BAN, LEAD, PICK, BATTLE = range(6)
MIN_SIZE, SIZE, BANS, TEAM = 6, 12, 3, 6
STEPS = SIZE + 1 + BANS + TEAM
SCENE_WIDTH = 8 + 7 * SIZE


def description():
    return {
        "stages": ["squad", "suit", "ban", "lead", "pick", "battle"],
        "min_squad": MIN_SIZE,
        "squad": SIZE,
        "bans": BANS,
        "lineup": TEAM,
        "stop": "last",
    }


class Draft(NamedTuple):
    choices: Array  # [2,12] seat-local warehouse indices or -1
    squad: Array  # [2,12] preview builds until SUIT, then equipped build indices
    suit: Array  # [2] own suit slot or -1 until locked
    left: Array  # [2,species] remaining quota, zero for a used ranked species
    banned: Array  # [2,12] whose own slots were banned
    order: Array  # [2,12] -1 unselected, 0 lead, 1..5 reserve
    stop: Array  # [2] closed selection for the current stage
    stage: Array
    t: Array  # zero-based step within this stage


class View(NamedTuple):
    stage: Array
    t: Array
    squad: Array  # [2,12] own candidate slots only
    builds: Array  # [2,12] own previews or equipped indices
    suit: Array  # [2] own suit only, zero until locked as in MatchEnv
    ids: Array  # [2,2,12] own, then opposing species
    banned: Array  # [2,2,12] own, then opposing bans
    order: Array  # [2,12] own selections only
    mask: Array  # [2,action_count] last slot is STOP


def start(pool):
    cuda_device()
    slots = jnp.full((2, SIZE), -1, jnp.int32)
    return Draft(
        slots,
        slots,
        jnp.full(2, -1, jnp.int32),
        jnp.broadcast_to(pool.cap, (2, pool.cap.size)),
        jnp.zeros_like(slots, dtype=bool),
        slots,
        jnp.zeros(2, dtype=bool),
        jnp.int32(SQUAD),
        jnp.int32(0),
    )


def empty(pool):
    """Explicit battle lineups have no participating warehouse or banned pets."""
    return start(pool)._replace(stage=jnp.int32(BATTLE))


def _pad(x, width):
    return jnp.pad(x, ((0, 0), (0, width - x.shape[1]), *((0, 0),) * (x.ndim - 2)))


def mask(d, pool):
    """Each side addresses its own warehouse and suit, then the opponent's ban slots."""
    box = pool.box
    width = box.action_count - 1
    count = (d.choices >= 0).sum(-1)
    available = box.species >= 0
    if not pool.wild:
        available &= jnp.take_along_axis(d.left, box.species.clip(min=0), axis=1) > 0
    available &= (~d.stop & (count < SIZE))[:, None]
    free = (d.squad >= 0) & ~d.banned & (d.order < 0)
    slots = jnp.where(d.stage == BAN, free[::-1], free & ~d.stop[:, None])
    slots &= d.stage != BATTLE
    options = jnp.where(
        d.stage == SQUAD,
        _pad(available, width),
        jnp.where(d.stage == SUIT, _pad(box.suits, width), _pad(slots, width)),
    )
    stop = ((d.stage == SQUAD) & (count >= MIN_SIZE)) | (d.stage == PICK) | ~options.any(-1)
    return jnp.concatenate((options, stop[:, None]), axis=-1)


def invalid(legal, actions):
    """Report invalid input independently for each seat before applying fallback."""
    actions = jnp.asarray(actions)
    stop = legal.shape[-1] - 1
    return (actions < 0) | (actions > stop) | ~legal[jnp.arange(2), actions.clip(0, stop)]


def advance(d, actions, pool, legal):
    """Resolve simultaneous choices, reusing the masks used by the policy."""
    bad = invalid(legal, actions)
    actions = jnp.where(bad, legal.argmax(-1), actions).astype(jnp.int32)
    end = actions == legal.shape[-1] - 1
    box = pool.box
    seats = jnp.arange(2)
    slots = jnp.arange(SIZE)
    packing, fitting = d.stage == SQUAD, d.stage == SUIT
    ban, lead, pick = d.stage == BAN, d.stage == LEAD, d.stage == PICK

    # Stopping is irreversible within a stage. Every player still choosing has
    # filled exactly t slots, even when the opponent stopped on an earlier step.
    take = packing & ~end
    write = take[:, None] & (slots == d.t)
    choices = jnp.where(write, actions[:, None], d.choices)
    k = actions.clip(0, box.species.shape[1] - 1)
    left = d.left
    if not pool.wild:
        species = box.species[seats, k].clip(min=0)
        remaining = jnp.where(pool.excludes[species], 0, left - pool.group[species])
        left = jnp.where(take[:, None], remaining, left)

    # Suit selection resolves the entire squad through the same variant/tier
    # column. The preview has no effect on the final equipped stats or moves.
    preview = box.builds[seats, k, box.suits.argmax(-1)]
    squad = jnp.where(write, preview[:, None], d.squad)
    suit = jnp.where(fitting, actions, d.suit)
    equipped = box.builds[seats[:, None], choices.clip(min=0), suit[:, None].clip(min=0)]
    squad = jnp.where(fitting & (choices >= 0), equipped, squad)

    selected = actions[:, None] == slots
    banned = d.banned | (ban & selected[::-1])
    order = jnp.where((lead | pick) & selected, jnp.where(lead, 0, d.t + 1), d.order)
    stop = d.stop | ((packing | pick) & end)
    packed = (d.t + 1 >= SIZE) | stop.all()
    remaining = (squad >= 0) & ~banned & (order < 0) & ~stop[:, None]
    picked = (d.t + 1 >= TEAM - 1) | ~remaining.any()
    change = (packing & packed) | fitting | (ban & (d.t + 1 >= BANS)) | lead | (pick & picked)
    stage = d.stage + change.astype(jnp.int32)
    t = jnp.where(change | (d.stage == BATTLE), 0, d.t + 1)
    return Draft(choices, squad, suit, left, banned, order, stop & ~change, stage, t), bad


def step(d, actions, pool):
    return advance(d, actions, pool, mask(d, pool))[0]


def _both(rows):
    return jnp.stack((rows, rows[::-1]), axis=1)


def _species(d, scenario):
    own = jnp.where(d.squad >= 0, scenario.builds[d.squad, 0], -1)
    return jnp.stack((own, jnp.where(d.stage >= BAN, own[::-1], -1)), axis=1)


def observe(d, scenario):
    """Return private warehouse choices with the public information available now."""
    return View(
        d.stage,
        d.t,
        d.choices,
        d.squad,
        jnp.maximum(d.suit, 0),
        _species(d, scenario),
        _both(d.banned),
        d.order,
        mask(d, scenario.pool),
    )


def add_scene(s, battle, *, options=None):
    """Keep the roster during combat. Hide all opening data until both sides lock in."""
    d = s.draft
    box = s.scenario.pool.box
    phase = jnp.concatenate((d.stage == jnp.arange(6), d.t[None] / SIZE))
    return jnp.concatenate(
        (
            jnp.broadcast_to(phase, (2, 7)),
            (d.suit[:, None] + 1) / box.suits.shape[1],
            (d.choices + 1) / box.species.shape[1],
            (d.squad + 1) / s.scenario.builds.shape[0],
            _species(d, s.scenario).reshape(2, -1) / 5000,
            _both(d.banned).reshape(2, -1),
            (d.order + 1) / TEAM,
            *((options,) if options is not None else ()),
            jnp.where(s.drafting, 0, battle),
        ),
        axis=-1,
    )


def _previews(box):
    return box.builds[
        jnp.arange(2)[:, None], jnp.arange(box.species.shape[1]), box.suits.argmax(-1)[:, None]
    ]


def compact_options(s, legal):
    """MLP input identifies each available build in the fixed scenario catalogue."""
    box = s.scenario.pool.box
    preview = (_previews(box) + 1) / s.scenario.builds.shape[0]
    choices = jnp.where(s.draft.stage == SQUAD, _pad(preview, legal.shape[-1]), 1.0)
    return jnp.where(s.drafting & legal, choices, 0)


def _features(scenario, index, tier):
    """Per-build identity, tier, species, element, soul, suit, trait, resists, stats and moves."""
    rows = scenario.build(index)
    ids = jnp.stack(
        (
            (index + 1) / scenario.builds.shape[0],
            (tier + 1) / 3,
            rows[..., 0] / 5000,
            rows[..., 6] / len(scenario.element_index),
        ),
        -1,
    )
    features = jnp.concatenate(
        (
            ids,
            rows[..., 1:6] / jnp.array([2500, 100, 100, 50, 50]),
            rows[..., 7:13] / 2000,
            scenario.move(rows[..., 13:])[..., 0] / 40000,
        ),
        axis=-1,
    )
    return jnp.where((index >= 0)[..., None], features, 0)


def warehouse_features(scenario):
    """Fixed candidate payloads, indexed by seat and local warehouse slot."""
    box = scenario.pool.box
    return _pad(_features(scenario, _previews(box), box.tier), scenario.action_count)


def action_features(s, *, width=None):
    """Twenty features per option. Opponent bans expose species only."""
    d, scenario = s.draft, s.scenario
    box = scenario.pool.box
    n = scenario.action_count if width is None else width
    if width is None:
        previews = warehouse_features(scenario)
    else:
        previews = scenario.choices.payload[:, :n]
    chosen = d.choices.clip(min=0)
    tiers = jnp.take_along_axis(box.tier, chosen, axis=1)
    selected = _features(scenario, d.squad, tiers)
    # Each suit is summarized over the actual private selections, including
    # all six adjusted stats. Padded slots cannot bias the average.
    fitted = box.builds[jnp.arange(2)[:, None], chosen]
    fitted = jnp.where((d.choices >= 0)[..., None], fitted, -1)
    suits = _features(scenario, fitted, jnp.broadcast_to(tiers[..., None], fitted.shape))
    suits = suits.sum(1) / jnp.maximum(1, (fitted >= 0).sum(1)[..., None])
    public = jnp.zeros_like(selected).at[..., 2].set(selected[::-1, :, 2])
    slots = jnp.where(d.stage == BAN, public, selected)
    return jnp.where(
        d.stage == SQUAD,
        previews,
        jnp.where(d.stage == SUIT, _pad(suits, n), _pad(slots, n)),
    )


def result(d):
    """Builds in selection order and actual lineup sizes. Unused slots are padded with zero."""
    at_rank = d.order[..., None] == jnp.arange(TEAM)
    team = jnp.where(at_rank, d.squad[..., None], 0).sum(1, dtype=jnp.int32)
    return team, (d.order >= 0).sum(-1, dtype=jnp.int32)


def unpicked_kings(d, king_flag):
    """Count all unselected kings, including bans, using a per-build flag table."""
    king = king_flag[d.squad.clip(min=0)].astype(bool)
    return (king & (d.squad >= 0) & (d.order < 0)).sum(-1, dtype=jnp.int32)
