"""Connect the policy's draft to the packed battle on CUDA.

The packed state owns the simulation. The other State fields project it for
observations, histories and diagnostics, and never drive combat mechanics.
"""

import jax
import jax.numpy as jnp

from ..engine import bp
from ..engine.actions import OPEN_COUNT
from ..engine.state import Transition, active_rows
from .observations import _reader

_I8, _I16, _I32 = jnp.int8, jnp.int16, jnp.int32


def _records(sc, raw):
    layout = sc.program.meta["layout"]
    sides = layout["B"]["s"] + jnp.arange(2) * layout["Side"]["sizeof"]
    pets = sides[:, None] + layout["Side"]["pet"] + jnp.arange(sc.size) * layout["Pet"]["sizeof"]
    return (
        _reader(raw, layout["B"], jnp.int32(0)),
        _reader(raw, layout["Side"], sides),
        _reader(raw, layout["Pet"], pets),
        sides,
    )


def rows(s):
    """Live forms, traits, elements and skill slots, including transformed benches."""
    sc = s.scenario

    def one(raw, team, stats):
        _, _, pet, _ = _records(sc, raw)
        base = sc.build(team)
        skills = pet("sk", _I16, 5)
        skills = jnp.where(skills > 0, skills - 1, sc.moves.shape[0] - 1)
        live = jnp.concatenate(
            (
                pet("id", _I32)[..., None],
                pet("sm", _I16)[..., None],
                base[..., 2:3],
                pet("trait", _I16)[..., None],
                base[..., 4:6],
                pet("type")[..., None],
                stats,
                skills,
            ),
            -1,
        )
        return jnp.where((team >= 0)[..., None], live, 0)

    f = one
    for _ in range(s.raw.ndim - 1):
        f = jax.vmap(f)
    return f(s.raw, s.team, s.stats)


def legal_mask(s):
    env = s.scenario.program.meta["layout"]["Env"]
    get = _reader(s.raw, env, jnp.int32(0))
    mask = get("mask", count=2 * OPEN_COUNT).reshape(2, OPEN_COUNT) != 0
    if s.draft is None:
        return mask
    mask = jnp.pad(mask, ((0, 0), (0, s.scenario.action_count - OPEN_COUNT)))
    return jnp.where(s.drafting, bp.mask(s.draft, s.scenario.pool), mask)


def _opening(s, team):
    sc = s.scenario
    count = (team >= 0).sum(-1)
    specs = jnp.where((team >= 0)[..., None], sc.specs[team], 0)
    if s.draft is not None:
        # Zero means infer kings from the lineup. A real draft passes an
        # explicit one-based reserve count, including banned candidates.
        kings = bp.unpicked_kings(s.draft, sc.kings)
        explicit = (s.draft.squad >= 0).any(-1)
        specs = specs.at[:, 0, 35].set(jnp.where(explicit, kings + 1, specs[:, 0, 35]))
    specs = jnp.pad(specs, ((0, 0), (0, bp.TEAM - sc.size), (0, 0)))
    offset = sc.program.meta["layout"]["Env"]["specs"] // 4
    raw = jax.lax.dynamic_update_slice_in_dim(s.raw, specs.ravel().astype(jnp.uint32), offset, 0)
    command = jnp.array(
        [
            1,
            count[0],
            count[1],
            s.challenger,
            s.rng[1],
            s.rng[0],
            sc.item_count,
            sc.pots,
            sc.mode,
            sc.round_limit,
            sc.options.retreat,
        ],
        _I32,
    )
    return raw, command


def _project(s, raw):
    sc = s.scenario
    b, side, pet, sides = _records(sc, raw)
    active = side("act")
    phase = b("phase")
    done = phase == 2
    winner = b("winner", _I8)
    outcome = jnp.where(done & (winner < 2), 1 - 2 * winner, 0)
    stats = jnp.concatenate((pet("hpmax", _I16)[..., None], pet("st", _I16, 5)), -1)
    current = lambda a: active_rows(a, active)
    status = jnp.pad(current(pet("status", _I8, 45)), ((0, 0), (0, 3)))
    kind = side("kind", _I8)
    potions = jnp.column_stack(
        (
            side("item", count=6),
            side("pot", _I16, 2),
            side("pot_seen", _I16),
            side("pot_n"),
            kind == 3,
        )
    )
    # Use the source fighter for the resolved skill. A hit can transform
    # either side or force an immediate change of the active fighter.
    slot = side("arg", _I8).clip(0, 4)
    # A voluntary entry can itself select a skill (e.g. soul 2038).
    actor = jnp.where(kind == 1, active, s.active)
    skills = active_rows(s.rows[..., 13:], actor)
    move = sc.move(skills[jnp.arange(2), slot])[:, 0]
    move = jnp.where(side("acted") != 0, move, 0)
    last = jnp.column_stack((move, b("prio", _I16, 2), side("atk_taken", _I32)))
    last = jnp.where(s.pending.any(), s.last, last)
    layout = sc.program.meta["layout"]
    fx = sides[:, None] + layout["Side"]["fx"] + jnp.arange(40) * layout["Timed"]["sizeof"]
    timed = _reader(raw, layout["Timed"], fx)
    who = timed("who", _I8)
    live = (jnp.arange(40) < side("nfx")[:, None]) & ((who < 0) | (who == active[:, None]))
    eid, turns = timed("eid", _I16), timed("turns", _I8)
    arg = timed("a", _I16)
    live &= (timed("fl") & 2) == 0  # TF_DELAY is not active until the next tick.
    remaining = jnp.where(turns > 0, turns, jnp.maximum(1, timed("cnt", _I8)))

    def clock(condition):
        return jnp.where(live & condition, remaining, 0).max(-1)

    # Timed effects reside on the hook owner. A bound effect (69, 761,
    # 2116's 5002) is stored on the caster even when it follows the target.
    # Keep sided clocks (4406, 4524) on their source as in the entity schema.
    source_cut = (eid == 761) | (eid == 5002) | (eid == 2366) | (eid == 2419)
    target_cut = (eid == 4703) | (eid == 5704)
    partial = (arg > 0) & (arg < 100)
    reduction = clock((source_cut & partial) | ((eid == 4233) & (arg >= 4)))
    denial = clock((source_cut & (arg >= 100)) | (eid == 5139) | (eid == 5919))
    # Include only conditions visible on the field. In particular, a hidden
    # bench soul can change healing without being observable by the opponent.
    soul = jnp.where(current(pet("hp", _I16)) > 0, current(pet("sm", _I16)), 0)
    burn = (current(pet("stmask", _I32)) & (1 << 2)) != 0
    local_block = clock(
        (target_cut & (arg >= 100))
        | (eid == 4142)
        | (eid == 4705)
        | ((eid == 4102) & (soul[::-1, None] == 2149))
    )
    fields = {
        "guard": side("shield", _I16),
        "barrier": side("cover", _I16),
        "age": jnp.maximum(0, b("turn", _I16) - side("in_turn", _I16)),
        "entries": current(pet("enters")),
        "entry_buff": clock(eid == 4233),
        "potion_lock": clock(eid == 5811),
        "maze": clock(eid == 5813),
        "maze_end": clock(eid == 5814),
        "qiong": clock(eid == 5621),
        "potion_backlash": clock(eid == 69)[::-1],
        "guiling": clock(eid == 5125),
        "drain_no_heal": clock(eid == 4406),
        "royal_suppress": clock(eid == 4524),
        "heal_block": clock(eid == 4423)[::-1],
        "no_heal": clock(eid == 679)[::-1],
        "less_heal": jnp.maximum(
            clock((target_cut & partial) | ((eid == 5203) & (arg >= 5)) | (eid == 5210)),
            jnp.maximum(reduction, soul == 1723)[::-1],
        ),
        "stop_healing": jnp.maximum(
            local_block, jnp.maximum(denial[::-1], burn & (soul[::-1] == 1829))
        ),
    }
    cols = jnp.array([sc.book.slots[key] for key in fields])
    effects = jnp.zeros_like(s.effects).at[:, cols].set(jnp.column_stack(tuple(fields.values())))
    return s._replace(
        raw=raw,
        rng=raw[:2][::-1],
        round=jnp.maximum(0, b("turn", _I16) - 1 + done),
        active=active,
        stats=stats,
        hp=pet("hp", _I16),
        pp=pet("pp", _I8, 5),
        seen=pet("seen") != 0,
        vanished=pet("gone") != 0,
        last=last,
        status=status,
        stages=current(pet("stage", _I8, 6)),
        effects=effects,
        pending=(phase == 1) & (current(pet("dead")) != 0),
        done=done,
        outcome=outcome,
        memory=pet("enters")[..., None],
        potions=potions,
    )


def begin(s):
    raw, command = _opening(s, s.team)
    raw, accepted = s.scenario.program.lane()(raw, command)
    state = _project(s, raw)
    return state._replace(done=state.done | (accepted <= 0))


def _potential(s):
    """BatchEnv potential is normalized by six even in smaller lineups."""
    opts = s.scenario.options
    _, _, pet, _ = _records(s.scenario, s.raw)
    alive = s.present & (pet("dead") == 0) & ~s.vanished
    hp = jnp.where(alive, s.hp / jnp.maximum(1, s.stats[..., 0]), 0).sum(-1)
    count = alive.sum(-1)
    return (opts.w_hp * (hp[0] - hp[1]) + opts.w_ko * (count[0] - count[1])) / 6


def step(s, actions, legal):
    """Issue one command per lane, even for mixed BP, replacement and normal turns."""
    sc = s.scenario
    command = jnp.pad(actions.astype(_I32), (1, 8)).at[0].set(2)
    raw = s.raw
    bad = jnp.bool_(False)
    if s.draft is not None:
        draft, invalid = bp.advance(s.draft, actions, sc.pool, legal)
        bad = s.drafting & invalid.any()
        opening = s.drafting & (draft.stage == bp.BATTLE)
        team, count = bp.result(draft)
        team = jnp.where(jnp.arange(bp.TEAM) < count[:, None], team, -1)
        s = s._replace(draft=draft, team=jnp.where(opening, team, s.team))
        start_raw, start_command = _opening(s, team)
        raw = jnp.where(opening, start_raw, raw)
        command = jnp.where(opening, start_command, jnp.where(s.drafting, 0, command))
    raw, accepted = sc.program.lane()(raw, command)
    changed = (command[0] != 0) & (accepted > 0)
    result = jax.tree.map(lambda new, old: jnp.where(changed, new, old), _project(s, raw), s)
    options = sc.options
    score = options.w_win * result.outcome
    if options.w_hp or options.w_ko:
        score += _potential(result) - _potential(s)
    reward = jnp.where(changed & (command[0] == 2), score, 0) * jnp.array([1.0, -1.0])
    return Transition(result, reward, bad | (accepted <= 0))
