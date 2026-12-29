"""Optional reproducible OpenSeer warehouse expansion, before scenario compilation.

All random draws use explicit JAX keys on CUDA. The static catalog compiler
resolves IDs and manual fields once. No variant selection occurs at reset.
"""

import json
import math
from collections.abc import Mapping
from numbers import Integral
from pathlib import Path
from types import MappingProxyType

import jax
import jax.numpy as jnp

from ..hardware import cuda_device
from . import catalog as c
from . import gear as g

_MANUAL = frozenset(
    [
        "nature",
        "ev",
        "iv",
        "marks",
        "trait",
        "trait_lv",
        "gems",
        "status_res",
        "res",
        "skills",
        "skills_adv",
        "tz",
        "source",
    ]
)
_TRAITS = (
    "坚硬",
    "主攻",
    "精准",
    "反击",
    "反攻",
    "借风",
    "瞬杀",
    "会心",
    "回避",
    "顽强",
    "吸血",
    "?",
)


def _distribution(table):
    # Integral weights are tenths of the pinned gear.py weights.
    entries = [item.split("=") for item in table.split()]
    return tuple(k for k, _ in entries), tuple(int(v) for _, v in entries)


_DISTRIBUTIONS = (
    _distribution(
        "威力=360 真伤=80 强能=60 爆伤=60 追命=30 绝命=30 疾风=20 麻痹=10 "
        "疲惫=10 迅雷=10 竭力=10 真目=5 秘咒=5 固伤=5 暴击=5 逆命=3 "
        "冰封=3 焚烬=3 感染=3 活力保留=3 失力=3 烧伤=2 冻伤=2 中毒=2 "
        "失明=1 失神=1 护盾回溯=3 护罩回溯=2 活力维持=2 活力消耗=2 活力恢复=1"
    ),
    _distribution(
        "主攻=380 真目=90 真伤=80 麻痹=60 疲惫=60 秘咒=20 护盾回溯=20 冰封=15 "
        "焚烬=15 感染=15 活力保留=15 护罩回溯=10 失力=10 速度=10 疾风=10 迅雷=10 "
        "活力维持=7 活力消耗=7 固伤=5 防御=4 特防=4 烧伤=3 冻伤=3 中毒=3 "
        "活力恢复=3 失明=2 失神=2"
    ),
)
_GEMS, _GEM_WEIGHTS = zip(*_DISTRIBUTIONS, strict=True)
_CTRL = (50, 50, 40, 30, 30, 10, 10, 10, 3, 3, 3, 3)
_WEAK = (50, 40, 40, 20, 20, 10, 10, 10, 5, 5, 5, 5, 5, 3, 3)
_REGULAR = max(len(p["learn"]) + len(p["learn_adv"]) for i, p in c.PETS.items() if i)


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(map(_freeze, value))
    return value


def _manual(fields):
    unknown = fields.keys() - _MANUAL
    if unknown:
        raise ValueError(f"Unknown manual build fields {sorted(unknown)}")
    return {k: v for k, v in fields.items() if v is not None}


def _probabilities(*values):
    if not all(0 <= v <= 1 for v in values):
        raise ValueError("Variation probabilities must be in [0, 1]")


def _draw_res(uniform):
    # Exponential races give a weighted permutation without replacement.
    def pick(noise, weights, n):
        return jax.lax.top_k(jnp.log1p(-noise) / jnp.asarray(weights), n)[1]

    ctrl = pick(uniform[:12], _CTRL, 3)
    weak = pick(uniform[12:27], _WEAK, 3)
    first, second = pick(uniform[27:33], (65, 13, 7, 10, 3, 2), 2)
    costs = jnp.asarray(g.RES_COST)
    level = jnp.where(uniform[33] < 0.8, 30, 19 + jnp.int32(9 * uniform[34]))
    rest = (costs <= 200 - costs[level]).sum() - 1
    levels = jnp.zeros(6, jnp.int32)
    focused = levels.at[first].set(level).at[second].set(rest)

    def upgrade(pair, slot):
        current, left = pair
        i = current[slot]
        cost = costs[i + 1] - costs[i]
        take = (i < 30) & (cost <= left)
        return (current.at[slot].add(jnp.int32(take)), left - cost * take), None

    # The remaining 10% distribute the budget by a shuffle of 30 levels per slot.
    sequence = jnp.argsort(uniform[35:215]) // 30
    (mixed, _), _ = jax.lax.scan(upgrade, (levels, jnp.int32(200)), sequence)
    face = jnp.asarray(g.RES_FACE)[jnp.where(uniform[33] < 0.9, focused, mixed)]
    return jnp.concatenate((ctrl, weak, face))


def _weighted(u, weights):
    w = jnp.asarray(weights)
    return (u[..., None] * w.sum() >= w.cumsum()[:-1]).sum(-1)


@jax.jit
def _roll(keys, tiers, lengths):
    """Use a fixed draw budget per candidate so locked fields never shift later draws."""

    def draw(key, width):
        noise = jax.random.uniform(key, (215 + 64 + 20 * _REGULAR,), dtype=jnp.float32)
        u = noise[215:279]
        # Twenty independent four-move samples without replacement.
        score = jnp.where(jnp.arange(_REGULAR) < width, noise[279:].reshape(20, _REGULAR), -1)
        permutations = jax.lax.top_k(score, 4)[1]
        return {
            "status": _draw_res(noise[:215]),
            "tier": _weighted(u[0], tiers),
            "trait": _weighted(u[1], (42, 35, 4, 3, 3, 3, 3, 1, 1, 1, 1, 3)),
            "gems": jnp.stack([_weighted(u[2:5], w) for w in _GEM_WEIGHTS]),
            "order": jnp.argsort(u[5:9]),
            "gem_order": jnp.argsort(u[9:13]),
            "wild": permutations,
            # The catalog decoder uses independent draw ranges for stones
            # (0..5), moves (6..24), gem placement (25..29) and build (30..36).
            "u": u[13:50],
        }

    return jax.vmap(draw)(keys, lengths)


def _draws(key, lengths=(4,), tiers=(0.5, 0.3, 0.2)):
    n = len(lengths)
    if len(tiers) != 3 or not all(math.isfinite(w) and w >= 0 for w in tiers) or not sum(tiers):
        raise ValueError("Expected three nonnegative tier weights with a positive sum")
    if not n:
        return []
    with jax.default_device(cuda_device()):
        if isinstance(key, Integral):
            key = jax.random.key(int(key))
        keys = jax.random.split(jax.device_put(key, cuda_device()), n)
        rows = _roll(keys, jnp.asarray(tiers, jnp.float32), jnp.asarray(lengths, jnp.int32))
        # The strings, heterogeneous learnable lists and optional overrides
        # below are host-side configuration data, consumed by gear.loadouts.
        data = {k: v.tolist() for k, v in rows.items()}
    return [{k: v[i] for k, v in data.items()} for i in range(n)]


def _pick(values, u):
    return values[int(u * len(values))]


def _stone(pet, r, phys=None):
    u = r["u"]
    elements = [t for t in c.PETS[pet]["type"].split("·") if t in c.STONE_TYPES]
    ty = _pick(elements if elements and u[0] < 0.5 else c.STONE_TYPES, u[1])
    if phys is None:
        phys = g.is_phys(pet)
    effect = 0 if u[2] >= 0.4 else (1 if u[3] < 0.3 else 2 + int(6 * u[4]))
    return c.stone(ty, "S" if u[5] < 0.8 else "A", "物理" if phys else "特殊", effect)


def random_stone(pet, key, phys=None):
    """Sample one external ID including category, grade and perfection bits."""
    return _stone(c.pet_id(pet), _draws(key)[0], phys)


def _attack(skill):
    return bool(skill) and c.SKILL_ROWS[c.SKILL_INDEX[skill]][1] < 2


def _resolve(pet, adv, skills):
    values = [c.to_move(pet, k, adv) for k in skills]
    if why := c.check_moves(pet, values, adv):
        raise ValueError(why)
    return values + [0] * (5 - len(values))


def _moves(pet, r, adv, base, swap, fifth, stones, wild):
    u = r["u"]
    ks = _resolve(pet, adv, base or c.default_moves(pet, adv))
    four, five = c.learnable(pet, adv)
    had = any(map(_attack, ks[:4]))
    if len(five) > 1 and u[6] < fifth:
        ks[4] = _pick([k for k in five if k != ks[4]], u[7])
    if u[8] < wild:
        for order in r["wild"]:
            trial = [four[i] for i in order]
            if not had or any(map(_attack, trial)):
                ks[:4] = trial
                break
    else:
        p = c.PETS[pet]
        pool = p["alts"] + (p["alts_adv"] if adv else [])
        for i in r["order"]:
            if u[9 + i] >= swap:
                break
            options = [k for k in pool if k not in ks]
            same = [k for k in options if ks[i] and _attack(k) == _attack(ks[i])]
            if same and u[13 + i] < 0.75:
                options = same
            if had and not any(map(_attack, ks[:i] + ks[i + 1 : 4])):
                options = list(filter(_attack, options))
            if options:
                ks[i] = _pick(options, u[17 + i])
    if c.PETS[pet]["soulmark"] in (2038, 2046) and u[21] < 0.5:
        i = 1 + int(3 * u[22])
        ks[0], ks[i] = ks[i], ks[0]
    if u[23] < stones and not any(map(c.is_stone, ks)):
        options = [i for i, k in enumerate(ks[:4]) if _attack(k)] or range(4)
        ks[_pick(options, u[24])] = _stone(pet, r)
    return tuple(_resolve(pet, adv, ks))


def random_moves(pet, key, adv=0, base=None, swap=0.35, fifth=0.5, stones=0.1, wild=0.0):
    """Sample five legal slots, keeping an attack if the base had one."""
    _probabilities(swap, fifth, stones, wild)
    pet = c.pet_id(pet)
    row = _draws(key, (len(c.learnable(pet, adv)[0]),))[0]
    return _moves(pet, row, adv, base, swap, fifth, stones, wild)


def _gems(pet, skills, r, adv, wild):
    u = r["u"]
    order = [skills[i] for i in r["gem_order"] if skills[i] and not c.is_stone(skills[i])]
    if u[25] < 0.8:
        order.sort(key=_attack, reverse=True)
    out = {}
    for i, k in enumerate(order[:3]):
        cat = int(not _attack(k))
        gem = _pick(tuple(c.GEMS), u[27 + i]) if u[26] < wild else _GEMS[cat][r["gems"][cat][i]]
        out[k] = ("攻击" if g.is_phys(pet, adv) else "特攻") if gem == "主攻" else gem
    return out


def random_gems(pet, skills, key, adv=0, wild=0.0):
    """Bind up to three gems to ordinary moves, indexed by external skill ID."""
    _probabilities(wild)
    pet = c.pet_id(pet)
    return _freeze(_gems(pet, _resolve(pet, adv, skills), _draws(key)[0], adv, wild))


def _res(r):
    indices = r["status"]
    names = [g.RES_CTRL[i] for i in indices[:3]] + [g.RES_WEAK[i] for i in indices[3:6]]
    return dict(zip(names, indices[6:], strict=True))


def random_res(key):
    """Allocate the 200-gem budget across three control and three weakness resistances."""
    return _freeze(_res(_draws(key)[0]))


def _build(pet, adv, manual, r, tier, vary, moves, wild):
    style = None
    if r:
        u = r["u"]
        tier = g.TIERS[r["tier"]]
        if u[30] < vary:
            style = _pick(tuple(g.STYLES), u[31])
    build = g.default_build(pet, adv, tier, style) | manual
    if "status_res" in manual:
        build["status_res"] = g.full_res(manual["status_res"])
    field = "skills_adv" if adv else "skills"
    override = manual.get(field) or manual.get("skills")
    skills = _resolve(pet, adv, override or c.default_moves(pet, adv))
    if override:
        build[field] = skills
    if r:
        if "trait" not in manual and vary and u[32] < max(0.6, vary):
            trait = _TRAITS[r["trait"]]
            if trait == "主攻":
                trait = "强袭" if g.is_phys(pet, adv) else "精神"
            build["trait"] = _pick(tuple(c.TRAITS), u[33]) if trait == "?" else trait
        if "status_res" not in manual and vary and u[34] < max(0.7, vary):
            build["status_res"] = _res(r)
        if field not in manual and "skills" not in manual and u[35] < moves:
            skills = _moves(pet, r, adv, skills, 0.35, 0.5, 0.1, wild)
            build[field] = skills
        if "gems" not in manual and u[36] < vary:
            build["gems"] = _gems(pet, skills, r, adv, 0.1)
    return _freeze(build)


def random_build(
    pet, key, adv=0, tiers=(0.5, 0.3, 0.2), vary=0.5, moves=0.5, wild=0.0, manual=None
):
    """One complete build with user-supplied fields locked across randomization."""
    _probabilities(vary, moves, wild)
    pet = c.pet_id(pet)
    row = _draws(key, (len(c.learnable(pet, adv)[0]),), tiers)[0]
    return _build(pet, adv, _manual(manual or {}), row, None, vary, moves, wild)


def warehouse(
    pets=None,
    *,
    key=0,
    variants=1,
    tiers=(1.0, 0.0, 0.0),
    vary=0.7,
    moves=0.5,
    wild=0.0,
    awakened=False,
    manual=None,
):
    """Return immutable candidate records for scenario.from_warehouse.

    Each species/form starts with its default build at the most likely tier.
    An explicit (pet, build) entry contributes exactly that one candidate.
    """
    _probabilities(vary, moves, wild)
    if not isinstance(variants, int) or variants < 1:
        raise ValueError("variants includes the default candidate and must be positive")
    if isinstance(manual, (str, Path)):
        manual = json.loads(Path(manual).read_bytes())
    locked = {
        c.pet_id(k): _manual(v) for k, v in (manual or {}).items() if not str(k).startswith("_")
    }
    if locked.keys() - c.PETS.keys() or 0 in locked:
        raise ValueError("Unknown species in manual builds")
    forms = []
    for item in c.implemented() if pets is None else pets:
        explicit = isinstance(item, tuple)
        pet = c.pet_id(item[0] if explicit else item)
        if not pet or pet not in c.PETS:
            raise ValueError(f"Unknown warehouse species {pet}")
        fields = locked.get(pet, {})
        if explicit:
            # Explicit entries are single builds. They can also be complete
            # records returned by random_build, including their tier and style.
            supplied = dict(item[1])
            tier = supplied.pop("tier", g.TIERS[0])
            style = supplied.pop("style", None)
            base = g.default_build(pet, tier=tier, style=style)
            forms.append((pet, 0, base | fields | _manual(supplied), False))
            continue
        count = 2 if awakened and c.PET_ROWS[c.PET_INDEX[pet]][27] else 1
        for adv in range(count):
            forms.extend((pet, adv, fields, i > 0) for i in range(variants))
    if not forms:
        raise ValueError("Empty warehouse")
    lengths = [len(c.learnable(pet, adv)[0]) for pet, adv, _, randomized in forms if randomized]
    draws = iter(_draws(key, lengths, tiers))
    tier = g.TIERS[tiers.index(max(tiers))]
    rows = []
    for pet, adv, fields, randomized in forms:
        build = _build(
            pet, adv, fields, next(draws) if randomized else None, tier, vary, moves, wild
        )
        rows.append(
            MappingProxyType({"pet": pet, "adv": adv, "tier": build["tier"], "build": build})
        )
    return tuple(rows)
