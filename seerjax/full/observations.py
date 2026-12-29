"""Both player views of one packed OpenSeer battle, including hidden information.

The seat dimension comes first. In tensors with two team dimensions, the
second is relative to that seat (self, opponent). The 18-action mask applies
to the battle only. During team construction use the draft's action mask.
"""

from functools import cache
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..hardware import cuda_device
from . import catalog


class Observations(NamedTuple):
    mask: jax.Array  # [2,18]
    g: jax.Array  # [2,62]
    pet: jax.Array  # [2,2,6,83]
    pet_id: jax.Array  # [2,2,6,12]
    sk: jax.Array  # [2,2,6,5,10]
    sk_id: jax.Array  # [2,2,6,5]
    fx: jax.Array  # [2,2,24,17]
    fx_id: jax.Array  # [2,2,24]
    suit_id: jax.Array  # [2,2,2]
    gem_id: jax.Array  # [2,2,6,5]
    sm_cnt: jax.Array  # [2,2,6,12]


_I8, _I16, _I32 = jnp.int8, jnp.int16, jnp.int32
_SKILLS = tuple(tuple(row[:4]) for row in catalog.SKILL_ROWS)
_STATUS_CLASS = tuple(
    {"控制": 1, "弱化": 2}.get(catalog.ST_CLASS.get(name), 0) for name in catalog.ST
)
# Status indices in observation order. Slots 56..71 are private or reserved.
_STATUS = (
    *range(3),
    *range(4, 17),
    *range(19, 25),
    *range(27, 34),
    35,
    39,
    25,
    26,
    34,
    38,
    36,
    37,
    40,
    41,
    42,
    44,
    43,
)
# Parameters which would reveal hidden HP, PP or stats. Some effects
# record an opponent's stats, so we must hide these from their holder.
_FX_SECRET = {
    True: {5018: 1, 5431: 31},
    False: {4512: 1, 5020: 127, 5456: 1, 2213: 1, 4128: 1, 2312: 1},
}


def _reader(raw, layout, base):
    """Read a scalar or fixed-size array from each record at byte offsets base."""

    def get(name, dtype=jnp.uint8, count=None):
        offset = (base + layout[name]) // jnp.dtype(dtype).itemsize
        if count is not None:
            offset = offset[..., None] + jnp.arange(count)
        data = jax.lax.bitcast_convert_type(raw, dtype).reshape(-1)
        return data[offset].astype(_I32)

    return get


def _columns(*items):
    return jnp.stack(jnp.broadcast_arrays(*items), -1)


def _views(own, other=None):
    return jnp.stack((own, (own if other is None else other)[::-1]), 1)


def _ids(own, other=None):
    return _views(own, other).astype(_I16)


@cache
def _counter_defs(group):
    """The first shown/skip entry ends the sequence of public counters."""
    source = catalog.read("counters.json")[group]
    cap = {"soul": 12, "suit": 4}[group]
    blank = [(0, 16, 0, 1.0)] * cap
    rows = [blank] * (max(map(int, source)) + 1)
    ops = set()
    for index, fields in source.items():
        row = blank.copy()
        for i, (slot, op, arg, div, _) in enumerate(fields[:cap]):
            if op >= 16:
                break
            row[i] = (slot, op, arg, div)
            ops.add(op)
        rows[int(index)] = row
    return rows, sorted(ops)


def _counters(group, ids, storage, turn, foe_act=None, foe_enters=None, seen=None):
    """Evaluate the declared counters and return both visibility variants."""
    rows, ops = _counter_defs(group)
    fields = jnp.asarray(rows, jnp.float32)[jnp.where((ids > 0) & (ids < len(rows)), ids, 0)]
    slot, op, arg = (fields[..., i].astype(_I32) for i in range(3))
    div = fields[..., 3]

    def read(x, where):
        # Each instruction is evaluated for all slots and then masked by op.
        return jnp.take_along_axis(x, where.clip(0, x.shape[-1] - 1), -1)

    def at(i):
        return read(storage, i)

    def first_position():
        matches = _columns(*(at(slot + i) == arg for i in range(4)))
        return jnp.where(matches.any(-1), jnp.argmax(matches, -1) + 1, 0) / div

    def status():
        kind = jnp.asarray(_STATUS_CLASS)[(v - 1).clip(0, len(_STATUS_CLASS) - 1)]
        return jnp.where(v == 0, 0, jnp.where(arg == 0, v / len(_STATUS_CLASS), kind == arg))

    def nonzero():
        count = jnp.cumulative_sum((storage != 0).astype(_I32), axis=-1, include_initial=True)
        return (read(count, slot + arg) - read(count, slot)) / div

    def drops():
        w = at(slot + 1)
        return sum((x >> k) & 7 for x in (v, w) for k in (0, 3, 6)) / div

    v = at(slot)
    scaled = (v / div).clip(-10, 10)
    formulas = (
        lambda: scaled,
        lambda: v != 0,
        lambda: v == arg,
        lambda: (v >> arg) & 1,
        lambda: jnp.where(v != 0, jnp.maximum(0, v + arg - turn + 1) / div, 0),
        lambda: jnp.where(at(arg) >= turn, scaled, 0),
        lambda: ((turn - jnp.maximum(1, v)) / div).clip(-10, 10),
        lambda: jnp.maximum(0, v - turn) / div,
        lambda: v >= 2 * turn,
        lambda: v == foe_act + 1,
        lambda: jnp.where(at(arg) == foe_act * 16 + foe_enters + 1, scaled, 0),
        first_position,
        status,
        lambda: v / div,
        nonzero,
        drops,
    )
    values = jnp.select([op == i for i in ops], [formulas[i]() for i in ops], 0.0)
    if seen is None:
        return values
    hidden_pp = (op == 13) & (((seen[..., None] >> arg) & 1) == 0)
    return values, jnp.where(hidden_pp, 0, values)


def _global(b, cfg, side, pet, alive, active):
    turn, phase = b("turn", _I16), b("phase")
    dead = pet("dead")[jnp.arange(2), active]
    head = _columns(
        turn / 50,
        phase == 0,
        phase == 1,
        (phase == 1) & (dead != 0),
        b("host", _I8) == jnp.arange(2),
        cfg("mode"),
        turn <= 1,
    )
    n = side("n")
    present = jnp.arange(6) < n[:, None]
    acted, cat = side("acted"), side("cat", _I8)
    stats = _columns(
        n / 6,
        (alive & present).sum(-1) / 6,
        (pet("seen") * present).sum(-1) / 6,
        side("shield", _I16) / 500,
        side("cover", _I16) / 500,
        side("expel"),
        *(
            jnp.minimum(side(name, _I32), 3000) / 1000
            for name in ("atk_dealt", "pink_taken", "true_taken")
        ),
        acted == 1,
        acted == 2,
        side("hit"),
        (cat == 0) | (cat == 1),
        cat == 2,
        side("switched"),
        side("deaths") / 6,
    )
    item, pot = side("item", count=6), side("pot", _I16, 2)
    gear = _counters("suit", side("suit", _I16), side("eq", _I16, 8), turn)
    items = jnp.concatenate((item[:, :3] / 5, (side("kind", _I8) == 3)[:, None], gear), -1)
    doses = _columns(
        (cfg("max_turn") - turn) / 50,
        item[:, 4] > 0,
        jnp.where(item[:, 4] > 0, pot[:, 0] / 300, 0),
        item[:, 5] > 0,
        jnp.where(item[:, 5] > 0, pot[:, 1] / 20, 0),
        side("pot_seen", _I16)[::-1] / 300,
        jnp.minimum(side("pot_n")[::-1], 10) / 10,
    )
    return jnp.concatenate(
        (head, _views(stats).reshape(2, -1), _views(items).reshape(2, -1), doses), -1
    )


def _pets(p, active, present, known, full, foe_stats):
    pet, trait = p("def", _I16), p("trait", _I16)
    hp, hpmax = p("hp", _I16), p("hpmax", _I16)
    live = _columns(
        hp / jnp.maximum(hpmax, 1),
        hp / 1000,
        hpmax / 1000,
        p("enters") > 0,
        p("fresh") != 0,
        pet == 0,
        p("revived") > 0,
    )
    stage = jnp.where(active[..., None], p("stage", _I8, 6) / 6, 0)
    stats = p("st", _I16, 5) / 500
    bits, ix = p("stmask", _I32, 2), jnp.arange(len(catalog.ST))
    has = ((bits[..., ix // 32] >> (ix % 32)) & 1) != 0
    classes = jnp.asarray(_STATUS_CLASS)
    flags = _columns(*((has & (classes == c)).any(-1) for c in (1, 2)))
    status = jnp.where(has, jnp.minimum(p("status", _I8, len(catalog.ST)) / 5, 1), 0)
    status = status[..., jnp.asarray(_STATUS)]
    rs_id, rs_v = p("rs_id", _I8, 6), p("rs_v", _I8, 6)
    private = jnp.concatenate(
        (
            p("r_crit", _I8, 6) / 100,
            jnp.where(trait != 0, p("trait_lv", _I16) / 5, 0)[..., None],
            rs_v / 100,
            jnp.zeros((*pet.shape, 3), jnp.float32),
        ),
        -1,
    )
    identifiers = _columns(pet, p("type"), p("sm", _I16))
    gear = jnp.concatenate(
        (
            _columns((trait & 255) * 16 + (trait >> 8), p("tz")),
            jnp.where((rs_id | rs_v) != 0, rs_id + 1, 0),
            jnp.zeros_like(pet[..., None]),
        ),
        -1,
    )

    def view(own):
        known_here = present if own else known
        show = own or full
        head = _columns(present, known_here, active, jnp.where(p("gone") != 0, 2, p("dead")), own)
        tail = jnp.concatenate(
            (
                live,
                stage,
                stats if show or foe_stats else jnp.zeros_like(stats),
                flags,
                status[..., :31],
                private if show else jnp.zeros_like(private),
                status[..., 31:],
            ),
            -1,
        )
        data = jnp.concatenate(
            (head * present[..., None], jnp.where(known_here[..., None], tail, 0)), -1
        )
        ids = jnp.concatenate((identifiers, gear if show else jnp.full_like(gear, -1)), -1)
        return data, jnp.where(known_here[..., None], ids, -1)

    own, own_ids = view(True)
    other, other_ids = view(False)
    return _views(own, other), _ids(own_ids, other_ids)


def _skills(b, p, active, present, known, full, foe_type):
    sk, slot = p("sk", _I16, 5), jnp.arange(5)
    definitions = jnp.asarray(_SKILLS, _I32)[sk]
    ext, cat, ty, power = (definitions[..., i] for i in range(4))
    pp, ppmax = p("pp", _I8, 5), p("ppmax", _I8, 5)
    seal = ((b("mk_seal", count=2)[:, None, None] >> slot) & 1) != 0
    usable = (pp > 0) & ~(active[..., None] & seal)
    chart = jnp.asarray(catalog.TABLES["chart"], jnp.float32)
    effect = jnp.where(cat == 2, 0, chart[ty, foe_type[:, None, None]] / 4)
    data = _columns(
        1,
        pp / jnp.maximum(ppmax, 1),
        pp / 10,
        usable,
        cat == 0,
        cat == 1,
        cat == 2,
        power / 200,
        effect,
        jnp.minimum(p("used", count=5), 10) / 10,
    )
    own = present[..., None]
    seen = ((p("sk_seen")[..., None] >> slot) & 1) != 0
    other = own if full else (known[..., None] & seen)
    public = sk if full else sk - jnp.where(ext < catalog.STONE0, (catalog.STONE0 - ext) & 7, 0)
    visible = _views(
        jnp.where((own & (sk != 0))[..., None], data, 0),
        jnp.where((other & (sk != 0))[..., None], data, 0),
    )
    return visible, _ids(jnp.where(own, sk, -1), jnp.where(other, public, -1))


def _effects(side, p, fx, active, alive, known, full):
    eid, who, flags = fx("eid", _I16), fx("who", _I8), fx("fl")
    slots = jnp.arange(40)
    bench = (who >= 0) & (who != active[:, None])
    exists = (eid != 0) & (slots < side("nfx")[:, None])
    seen = jnp.where(jnp.arange(6) < side("n")[:, None], p("seen"), 0)
    seen_mask = (seen << jnp.arange(6)).sum(-1)
    ordinary = _columns(
        1,
        fx("turns", _I8).clip(0, 10) / 5,
        fx("cnt", _I8).clip(0, 10) / 5,
        (flags & 1) != 0,
        (flags & 2) != 0,
        who < 0,
        (flags & 32) != 0,
        jnp.where((flags & 8) != 0, 1, jnp.where((flags & 128) != 0, 0.5, 0)),
    )

    def view(own):
        # Keep original order within both groups. Active and team effects
        # take precedence over visible bench marks at the 24-entry limit.
        visible = alive if own else alive & known
        kept = exists & (~bench | visible[jnp.arange(2)[:, None], who.clip(0, 5)])
        rank = slots + jnp.where(kept, bench * 40, 80)
        index = jax.lax.top_k(-rank, 24)[1]
        args = fx("a", _I16, 7)
        if not full:
            secret = 0
            for code, mask in _FX_SECRET[own].items():
                secret = jnp.where(eid == code, mask, secret)
            args = jnp.where(((secret[..., None] >> jnp.arange(7)) & 1) != 0, 0, args)
            if not own:
                hidden = (eid == 4628) | (eid == 4222)
                first = args[..., 0]
                args = args.at[..., 0].set(jnp.where(hidden, first & seen_mask[:, None], first))
        last = _columns(args[..., 0].clip(-20, 20) / 5, jnp.where(bench, (who + 1) / 6, 0))
        data = jnp.concatenate((ordinary, (args / 100).clip(-10, 10), last), -1)
        gather = (jnp.arange(2)[:, None], index)
        return jnp.where(kept[..., None], data, 0)[gather], jnp.where(kept, eid, 0)[gather]

    own, own_ids = view(True)
    other, other_ids = view(False)
    return _views(own, other), _ids(own_ids, other_ids)


def observe(s, *, info="seen", foe_stats=False):
    """Project a single packed battle into 11 full-precision observation tensors.

    The static visibility mode is 'seen' for revealed pets only, 'names' for
    the full team list, or 'full' to expose both loadouts. foe_stats adds only
    the five combat stats of a known opponent. Potion doses retain their own
    visibility rules in every mode.
    """
    cuda_device()
    if info not in ("seen", "names", "full"):
        raise ValueError(f"Unknown information mode {info!r}")
    full = info == "full"
    layout, raw = s.scenario.program.meta["layout"], s.raw
    env = _reader(raw, layout["Env"], jnp.int32(0))
    start = layout["Env"]["b"]
    b = _reader(raw, layout["B"], jnp.int32(start))
    cfg = _reader(raw, layout["Cfg"], jnp.int32(start + layout["B"]["cfg"]))
    base = start + layout["B"]["s"] + jnp.arange(2) * layout["Side"]["sizeof"]
    side = _reader(raw, layout["Side"], base)

    def records(key, kind, count):
        offset = base[:, None] + layout["Side"][key] + jnp.arange(count) * layout[kind]["sizeof"]
        return _reader(raw, layout[kind], offset)

    pet, fx = records("pet", "Pet", 6), records("fx", "Timed", 40)
    act = side("act")
    active = jnp.arange(6) == act[:, None]
    foe = (jnp.arange(2)[::-1], act[::-1])
    present = pet("def", _I16) >= 0
    alive = present & (pet("dead") == 0) & (pet("gone") == 0)
    known = present & ((info != "seen") | (pet("seen") != 0))
    stats, pet_ids = _pets(pet, active, present, known, full, foe_stats)
    skills, skill_ids = _skills(b, pet, active, present, known, full, pet("type")[foe])
    effects, effect_ids = _effects(side, pet, fx, act, alive, known, full)
    gems = jnp.where(present[..., None], pet("gem", count=5), 0)
    # Pet.v[14] and Pet.w[8] are contiguous in the packed state.
    counters, public = _counters(
        "soul",
        pet("sm", _I16),
        pet("v", _I16, 22),
        b("turn", _I16),
        act[::-1, None, None],
        pet("enters")[foe][:, None, None],
        pet("sk_seen"),
    )
    return Observations(
        env("mask", count=36).reshape(2, 18).astype(jnp.uint8),
        _global(b, cfg, side, pet, alive, act),
        stats,
        pet_ids,
        skills,
        skill_ids,
        effects,
        effect_ids,
        _ids(_columns(side("suit", _I16), side("title", _I16))),
        _ids(gems, gems if full else jnp.where(present[..., None], -1, gems)),
        _views(
            jnp.where(present[..., None], counters, 0),
            jnp.where(known[..., None], counters if full else public, 0),
        ),
    )
