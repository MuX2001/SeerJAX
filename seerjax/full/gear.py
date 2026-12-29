"""Pack OpenSeer 1.3.16 loadouts and calculate the full panel matrix on CUDA.

Static configuration is expressed in external IDs. Panels are HP, physical
attack, defense, special attack, special defense and speed, in that order.
"""

from collections.abc import Mapping
from functools import cache
from itertools import product
from numbers import Integral

import jax
import jax.numpy as jnp

from ..hardware import cuda_device
from . import catalog as c

_GEAR = c.read("gear.json")
SUIT_INFO = {int(i): row for i, row in _GEAR["suits"].items()}
TITLE_INFO = {row["id"]: dict(row, name=name) for name, row in _GEAR["titles"].items()}
SUITS = {row["name"]: i for i, row in SUIT_INFO.items()}
TITLES = {name: row["id"] for name, row in _GEAR["titles"].items()}
TITLE_EXTERNAL = {i - 512: i for i in TITLE_INFO}
VISORS = _GEAR["visors"]
MARKS = _GEAR["marks"]
DIM = ("体力", "攻击", "防御", "特攻", "特防", "速度")
NATURES = {
    n: (i, j)
    for i, line in enumerate(
        (
            "孤独 固执 调皮 勇敢",
            "大胆 顽皮 无虑 悠闲",
            "保守 稳重 马虎 冷静",
            "沉着 温顺 慎重 狂妄",
            "胆小 急躁 开朗 天真",
        ),
        1,
    )
    for n, j in zip(line.split(), [k for k in range(1, 6) if k != i], strict=True)
} | {"认真": (0, 0)}
ALIASES = {
    "晨曦": "晨曦之星战甲",
    "圣芒": "圣芒佑界套装",
    "影翼": "影翼裁决",
    "天光": "天光云影战甲",
    "时空": "时空战甲套装",
    "毒液": "毒液战甲",
    "皇御": "皇御神临战甲",
    "胜天": "胜天之命战甲",
    "御风": "御风套装",
    "腐蚀者": "腐蚀者套装",
    "永夜": "永夜玄铠",
    "耀世": "耀世战铠",
    "苍星": "苍星战甲",
    "空元": "空元战甲",
}
META_SUITS = tuple(
    (
        name,
        "星光之旅" if name == "影翼" else "神话",
        "" if name == "腐蚀者" else "漫游者-AH",
        weight,
    )
    for name, weight in zip(
        ["晨曦", "影翼", "天光", "圣芒", "时空", "毒液", "皇御", "胜天", "腐蚀者", "御风"],
        (60, 10, 6, 6, 4, 4, 3, 3, 2, 2),
        strict=True,
    )
)
TIERS = ("标准", "高配", "顶配")
# EV positions for 254/252/4 points, nature bonus, mark scoring profile.
# -1 denotes the fighter's primary attack.
STYLES = {
    "攻体": ((-1, 0, 5), -1, "体"),
    "攻速": ((5, -1, 0), 5, "速"),
    "速体": ((5, 0, -1), 5, "速"),
    "爆攻": ((-1, 5, 0), -1, "攻"),
    "物盾": ((2, 0, 4), 2, "体"),
    "特盾": ((4, 0, 2), 4, "体"),
    "双防": ((2, 4, 0), 2, "盾"),
}
_ROLE = {
    "体": (1, 0.8, 0.5, 0.5, 0.4),
    "速": (0.4, 0.8, 0.4, 0.4, 3),
    "攻": (0.4, 3, 0.4, 0.4, 0.6),
    "盾": (0.7, 0.3, 1.5, 1.5, 0.2),
    "压防": (0.5, 0.9, -1.2, -1.2, 0.9),
    "总": (1,) * 5,
}
_EMPTY = (0,) * 6
DEFAULT_RES = (35, 35, 35, 0, 0, 5)
RES_FACE = tuple(10 + k + max(k - 15, 0) for k in range(31))
RES_COST = tuple(sum(2 * (1 + i // 6) for i in range(k)) for k in range(31))
RES_CTRL = [
    "睡眠",
    "害怕",
    "疲惫",
    "冰封",
    "麻痹",
    "焚烬",
    "空定",
    "石化",
    "瘫痪",
    "感染",
    "神游",
    "诅咒",
]
RES_WEAK = [
    "烧伤",
    "冻伤",
    "中毒",
    "易燃",
    "失明",
    "混乱",
    "衰弱",
    "流血",
    "束缚",
    "寄生",
    "失神",
    "沉默",
    "臣服",
    "凝滞",
    "沸涌",
]


def suit_id(suit):
    return SUITS[ALIASES.get(suit, suit)] if isinstance(suit, str) and suit else int(suit or 0)


def title_id(title):
    return TITLES[title] if isinstance(title, str) and title else int(title or 0)


def outfits():
    """Iterate all compatible combinations, including missing pieces."""
    for s, t in product((0, *SUIT_INFO), (0, *TITLE_INFO)):
        yield s, t, ""
        if not s or SUIT_INFO[s]["visor"]:
            for visor in VISORS:
                yield s, t, visor


def race(pet, adv=0):
    p = c.PETS.get(pet, c.PETS[0])
    return (adv and p.get("race_adv")) or p["race"]


def is_phys(pet, adv=0):
    r = race(pet, adv)
    return r[1] >= r[3]


def six(values, fill=0):
    if isinstance(values, Integral):
        return [int(values)] * 6
    if isinstance(values, Mapping):
        if set(values) - set(DIM):
            raise ValueError("Unrecognized stat name")
        return [int(values.get(k, fill)) for k in DIM]
    result = list(map(int, values)) or [fill] * 6
    if len(result) != 6:
        raise ValueError("Expected six stat entries")
    return result


def check_marks(marks, pet=None):
    if len(marks) > 3:
        return "At most three marks"
    series, exclusive = {}, False
    for name in marks:
        if not isinstance(name, str):
            continue
        if name not in MARKS:
            return f"Unknown mark {name}"
        mark = MARKS[name]
        if mark["pets"]:
            if exclusive or (pet is not None and pet not in mark["pets"]):
                return f"Incompatible personal mark {name}"
            exclusive = True
        else:
            group = mark["class"] or name
            series[group] = series.get(group, 0) + 1
            if series[group] > 2:
                return f"At most two marks from {group}"
    return ""


_PERSONAL = {}
for _name, _row in MARKS.items():
    for _pet in _row["pets"]:
        _PERSONAL.setdefault(_pet, []).append(_name)


def own_mark(pet):
    return max(((sum(MARKS[m]["stat"]), m) for m in _PERSONAL.get(pet, ())), default=(0, ""))[1]


@cache
def _mark_order(role, phys):
    hp, attack, defense, spd, speed = _ROLE[role]
    attack1, attack2 = (attack, 0) if phys else (0, attack)
    weights = (1,) * 6 if role == "总" else (hp, attack1, defense, attack2, spd, speed)

    def score(name):
        return -sum(a * b for a, b in zip(weights, MARKS[name]["stat"], strict=True)), name

    return sorted(MARKS, key=score)


@cache
def _best_marks(pet, role, tier, phys):
    ranked = _mark_order(role, phys)
    cap = (240, 265, 9999)[TIERS.index(tier)]
    if tier == "标准" and role != "压防":
        group = next(
            m for m in ranked if MARKS[m]["class"] == "巅峰圣战系列" and not MARKS[m]["pets"]
        )
        extra = next((m for m in ranked if pet in MARKS[m]["pets"]), None)
        return group, group, extra or next(m for m in ranked if MARKS[m]["class"] == "V8系列")
    selected = []
    for name in ranked:
        row = MARKS[name]
        total = sum(row["stat"])
        if role == "压防" and total > cap:
            continue
        if row["pets"]:
            if pet not in row["pets"]:
                continue
        elif tier != "顶配" and total > 265:
            continue
        while len(selected) < 3 and not check_marks([*selected, name], pet):
            selected.append(name)
        if len(selected) == 3:
            break
    return tuple(selected)


def best_marks(pet, role="体", tier="标准", phys=True):
    return list(_best_marks(pet if pet in _PERSONAL else 0, role, tier, phys))


def res_cost(value):
    return next((cost for pct, cost in zip(RES_FACE, RES_COST, strict=True) if pct >= value), 10**6)


def res_top(gems):
    return max(pct for pct, cost in zip(RES_FACE, RES_COST, strict=True) if cost <= gems)


def full_res(sr=None):
    """Fill remaining control and weakness slots from a 200-gem budget."""
    sr = {str(k): int(v) for k, v in (sr or {}).items()}
    left = max(0, 200 - sum(map(res_cost, sr.values())))
    out = {}
    for cls, labels in (("控制", RES_CTRL), ("弱化", RES_WEAK)):
        fixed = {k: v for k, v in sr.items() if c.ST_CLASS.get(k) == cls}
        out.update(fixed)
        for name in [k for k in labels if k not in fixed][: max(0, 3 - len(fixed))]:
            out[name] = res_top(left)
            left -= res_cost(out[name])
    return sr if len(out) > 6 else out


def style_of(build):
    hp, _, defense, _, spd, speed = six(build["ev"])
    if defense > 200:
        return "双防" if spd > 200 else "物盾"
    if spd > 200:
        return "特盾"
    if speed > 200:
        return "速体" if hp > 200 else "攻速"
    return "攻体"


def default_build(pet, adv=0, tier="标准", style=None):
    if tier not in TIERS:
        raise ValueError(f"Unknown mark tier {tier}")
    phys = is_phys(pet, adv)
    main = 1 if phys else 3
    indices, up, role = STYLES[style or "攻体"]
    ev = {DIM[main if i < 0 else i]: v for i, v in zip(indices, (254, 252, 4), strict=True)}
    effect = (main if up < 0 else up, 3 if phys else 1)
    nature = next(name for name, pair in NATURES.items() if pair == effect)
    if pet == 4661:
        role = "总"
    elif pet in (3056, 3512, 3637):
        role = "压防"
    if style or tier != "标准" or role in ("总", "压防"):
        marks = best_marks(pet, role, tier, phys)
    else:
        marks = ["圣战之渊α" if phys else "圣战之鸿α"] * 2 + [
            own_mark(pet) or ("V8-05" if phys else "V8-06")
        ]
    return {
        "nature": nature,
        "ev": ev,
        "iv": 31,
        "marks": marks,
        "trait": "坚硬",
        "trait_lv": 5,
        "gems": None,
        "tier": tier,
        "style": style or "攻体",
        "status_res": full_res({"疲惫": 55, "睡眠": 18, "害怕": 10}),
        "source": "通用规则",
    }


def default_gems(pet, skills, phys=None):
    if phys is None:
        phys = is_phys(pet)
    regular = [k for k in skills[:4] if k and not c.is_stone(k)]
    attr = lambda k: c.SKILL_ROWS[c.SKILL_INDEX[k]][1] == 2
    chosen = sorted(regular, key=attr)[:3]
    return {k: ("攻击" if phys else "特攻") if attr(k) else "威力" for k in chosen}


def _id(value, table):
    return table[value] if isinstance(value, str) and not value.isdecimal() else int(value)


def _put(row, start, width, seq):
    values = list(map(int, seq))
    if len(values) > width:
        raise ValueError(f"Spec field at offset {start} can contain at most {width} values")
    row[start : start + len(values)] = values


def _spec(
    pet=0,
    skills=None,
    stats=None,
    bonus=None,
    res=(),
    trait=0,
    trait_lv=0,
    adv=0,
    suit=0,
    title=0,
    gems=(),
    status_res=None,
    tz=0,
    kings=0,
):
    pet = c.pet_id(pet)
    row = [0] * c.SPEC_N
    row[0] = pet
    if skills is not None:
        moves = [c.to_move(pet, k, adv) for k in skills]
        if any(k and k not in c.SKILL_INDEX for k in moves):
            raise ValueError(f"Unknown move ID in {moves}")
        _put(row, 1, 5, moves)
    if stats is not None:
        row[6:12] = six(stats)
    elif bonus is not None:
        info = c.PET_ROWS[c.PET_INDEX.get(pet, 0)]
        base = info[16:22] if adv and info[27] else info[2:8]
        row[6:12] = [a + b for a, b in zip(base, six(bonus), strict=True)]
    _put(row, 12, 6, res)
    row[18:23] = [_id(trait, c.TRAITS), int(trait_lv), int(adv), suit_id(suit), title_id(title)]
    _put(row, 23, 5, (_id(g, c.GEMS) for g in gems))
    _put(row, 28, 6, (_id(k, c.ST) | (int(v) << 8) for k, v in (status_res or {}).items()))
    row[34:36] = [_id(tz, c.TZ), int(kings)]
    return row


def spec(pet=0, **fields):
    """Raw 36-word Spec with zero sentinels for engine-default moves and panel."""
    return jnp.asarray(_spec(pet, **fields), jnp.int32, device=cuda_device())


def _growth(pet, nature, ev, marks, adv, iv, race_=None):
    e, g = six(ev), six(iv, 31)
    if min(e) < 0 or max(e) > 255 or sum(e) > 510 or min(g) < 0 or max(g) > 31:
        raise ValueError("EVs must be 0–255 with at most 510 total, IVs 0–31")
    bonus = [MARKS[m]["stat"] if isinstance(m, str) else six(m) for m in marks]
    if len(bonus) > 3:
        raise ValueError("At most three marks")
    return (
        six(race_ if race_ is not None else race(pet, adv)),
        e,
        g,
        NATURES[nature],
        bonus + [_EMPTY] * (3 - len(bonus)),
    )


def _equipment(suit, title, visor, *_):
    sid, tid = suit_id(suit), title_id(title)
    if (sid and sid not in SUIT_INFO) or (tid and tid not in TITLE_INFO):
        raise ValueError(f"Unknown outfit IDs for suit {sid} or title {tid}")
    s, t = SUIT_INFO.get(sid, {}), TITLE_INFO.get(tid, {})
    v = VISORS[visor] if visor and s.get("visor", True) else {}
    return (
        [sid, tid],
        [a.get("fix", _EMPTY) for a in (s, t, v)],
        [a.get("pct", _EMPTY) for a in (s, v)],
    )


def _columns(rows):
    return tuple(jnp.asarray(x, jnp.int32, device=cuda_device()) for x in zip(*rows, strict=True))


@jax.jit
def _panels(growth, gear):
    race_, ev, iv, nature, marks = growth
    _, fixes, rates = gear
    # Keep quarter points until after nature. Integer arithmetic avoids
    # rounding the 1.1 and 0.9 multipliers in float32.
    stats4 = (race_ * 2 + iv + jnp.array([110, 5, 5, 5, 5, 5])) * 4 + ev
    columns = jnp.arange(6)
    factor = 10 + (columns == nature[:, :1]) - (columns == nature[:, 1:])
    trained = stats4 * factor // 40
    base = trained + marks.sum(1) + jnp.array([40, 25, 25, 25, 25, 20])
    dressed = base[:, None] + fixes.sum(1)
    return dressed * (100 + rates.sum(1)) // 100 + jnp.array([20, 0, 0, 0, 0, 0])


def panel(pet, nature="认真", ev=(), marks=(), suit=0, title=0, visor="", adv=0, race_=None, iv=31):
    growth = _growth(c.pet_id(pet), nature, ev, marks, adv, iv, race_)
    return _panels(_columns([growth]), _columns([_equipment(suit, title, visor)]))[0, 0]


def _candidate(
    pet,
    adv=0,
    tier="标准",
    style=None,
    build=None,
    skills=None,
    stats=None,
    res=DEFAULT_RES,
    **fields,
):
    pet = c.pet_id(pet)
    if pet not in c.PETS:
        raise ValueError(f"Unknown OpenSeer species {pet}")
    if adv not in (0, 1) or (adv and not c.PETS[pet].get("race_adv")):
        raise ValueError(f"Unknown awakening {adv} for species {pet}")
    b = default_build(pet, adv, tier, style) | (build or {}) | fields
    override = skills if skills is not None else (adv and b.get("skills_adv")) or b.get("skills")
    if override:
        moves = [c.to_move(pet, k, adv) for k in override]
        if why := c.check_moves(pet, moves, adv):
            raise ValueError(why)
    else:
        # Gems bind to the recommended slots. An all-zero move vector
        # delegates form-dependent slot fallback to the battle program.
        moves = c.default_moves(pet, adv)
    gems = b.get("gems")
    if gems is None:
        gems = default_gems(pet, moves, is_phys(pet, adv))
    if isinstance(gems, Mapping):
        if len(gems) > 3:
            raise ValueError("At most three gem bindings")
        gems = [gems.get(k, gems.get(str(k), 0)) for k in moves[:4]]
    if len(gems) > 4 or sum(bool(v) for v in gems) > 3:
        raise ValueError("Up to three gems can be bound to regular move slots")
    if why := check_marks(b["marks"], pet):
        raise ValueError(why)
    row = _spec(
        pet,
        moves if override else None,
        stats,
        res=b.get("res") or res,
        trait=b["trait"],
        trait_lv=b["trait_lv"],
        adv=adv,
        gems=gems,
        status_res=b["status_res"],
        tz=b.get("tz", 0),
        kings=b.get("kings", 0),
    )
    growth = _growth(pet, b["nature"], b["ev"], b["marks"], adv, b["iv"])
    return row, growth


@jax.jit
def _assemble(rows, growth, equipment):
    panels = _panels(growth, equipment)
    fixed = rows[:, None, 6:12]
    stats = jnp.where(fixed[..., :1] > 0, fixed, panels)
    result = jnp.broadcast_to(rows[:, None], (*stats.shape[:2], c.SPEC_N))
    return result.at[..., 6:12].set(stats).at[..., 21:23].set(equipment[0])


def loadouts(candidates, outfits=META_SUITS):
    """Compile each candidate once across the requested team outfits to [K,L,36]."""
    rows, growth = zip(*(_candidate(**item) for item in candidates), strict=True)
    equipment = _columns([_equipment(*outfit) for outfit in outfits])
    return _assemble(
        jnp.asarray(rows, jnp.int32, device=cuda_device()), _columns(growth), equipment
    )


def loadout(pet, build=None, suit="晨曦", title="神话", visor="漫游者-AH", **fields):
    candidate = dict(pet=pet, build=build, **fields)
    return loadouts([candidate], [(suit, title, visor)])[0, 0]
