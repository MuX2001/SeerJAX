"""OpenSeer 1.3.16 roster, numeric definitions and move selection.

External IDs identify user choices. Packed battle tables use dense indices.
The source data is imported once with import_catalog.py.
"""

import hashlib
import json
from functools import cache

import jax.numpy as jnp

from ..data.paths import JAX_DATA
from ..hardware import cuda_device
from .import_catalog import FROZEN, REVISION, VERSION

ROOT = JAX_DATA / ("openseer-" + REVISION[:8])


def read(name):
    raw = (ROOT / name).read_bytes()
    if name in FROZEN and hashlib.sha256(raw).hexdigest() != FROZEN[name]:
        raise ValueError(f"Unexpected OpenSeer catalog contents in {name}")
    return json.loads(raw)


MANIFEST = read("manifest.json")
if (MANIFEST["revision"], MANIFEST["version"]) != (REVISION, VERSION):
    raise ValueError("Expected OpenSeer 1.3.16 catalog data from revision 9417bbca")
ROSTER = read("roster.json")
TABLES = read("tables.json")
PETS = {p["id"]: p for p in ROSTER["pets"]}
PET_INDEX = {p[0]: i for i, p in enumerate(TABLES["pets"])}
SKILL_INDEX = {int(k): i for k, i in ROSTER["skills"].items()}
SKILL_NAMES = {int(k): name for k, name in ROSTER["skill_names"].items()}
TYPES = [(0, ""), *map(tuple, ROSTER["types"][1:])]
TYPE_PARTS = tuple((a, b) for _, a, b in TABLES["types"])
POOLS = {
    pool["type"]: (pool["quantity"], frozenset(p["id"] for p in pool["pets"]))
    for pool in read("pvp_pools.json")["competitive"]
}
ACTIVE_SOULS = frozenset(TABLES["registered"]["sm"])
ACTIVE_EFFECTS = frozenset(TABLES["registered"]["eff"])
SPEC_N = 36


def _skill_row(row):
    offset, n = row[10:]
    effects = [eid for eid, _, _ in TABLES["uses"][offset : offset + min(n, 9)]]
    return [
        *row[:10],
        n,
        *effects,
        *([0] * (9 - len(effects))),
        sum(e in ACTIVE_EFFECTS for e in effects),
    ]


def _pet_row(row):
    i, ty, panel, moves, soul, alt, panel2, moves2, _ = row
    return [
        i,
        ty,
        *panel,
        *moves,
        soul,
        alt,
        int(soul in ACTIVE_SOULS),
        *panel2,
        *moves2,
        int(alt in ACTIVE_SOULS),
    ]


SKILL_ROWS = tuple(map(_skill_row, TABLES["skills"]))
PET_ROWS = tuple(map(_pet_row, TABLES["pets"]))
KINGS = frozenset(
    row[0]
    for row in PET_ROWS[1:]
    if any(i and 760 in SKILL_ROWS[i][11:20] for i in (*row[8:13], *row[22:27]))
)


def _device(rows, dtype=jnp.int32):
    return jnp.asarray(rows, dtype=dtype, device=cuda_device())


def pet_table():
    """[P,28] base and awakened stats, move indices, soul IDs and registrations."""
    return _device(PET_ROWS)


def skill_table():
    """[S,21] move definitions, nine effect IDs and registered effect count."""
    return _device(SKILL_ROWS)


def type_parts():
    return _device(TYPE_PARTS)


def type_chart():
    return _device(TABLES["chart"], jnp.float32)


def skill_effects():
    """[S,9,5] effect ID and first four args per slot. TABLES retains all args."""
    skills = _device(TABLES["skills"])
    pos = jnp.arange(9)
    use = _device(TABLES["uses"])[skills[:, 10:11] + pos]
    valid = pos < skills[:, 11:12]
    ix = jnp.arange(4)
    args = _device(TABLES["arguments"])[use[..., 2:3] + ix]
    return jnp.concatenate(
        (
            jnp.where(valid, use[..., 0], -1)[..., None],
            jnp.where(valid[..., None] & (ix < use[..., 1:2]), args, 0),
        ),
        -1,
    )


@cache
def soulmark_items():
    return {int(k): v for k, v in read("ir.json").items()}


@cache
def by_name():
    # Prefer the hand-authored entry when more than one ID has the same name.
    rows = sorted(PETS.values(), key=lambda p: not p.get("tail"))
    return {p["name"]: p["id"] for p in rows}


def pet_id(pet):
    if isinstance(pet, str) and not pet.isdecimal():
        return by_name()[pet]
    return int(pet)


def implemented(level=1.0, awakened=False):
    """Filter using the pinned source's registration flags, independent of legality."""
    result = []
    for p in PET_ROWS[1:]:
        if PETS[p[0]].get("tail") or not (p[27] if awakened else p[15] or not p[13]):
            continue
        moves = [SKILL_ROWS[k] for k in (p[22:27] if awakened else p[8:13]) if k]
        if moves and sum(m[20] for m in moves) >= level * sum(m[10] for m in moves):
            result.append(p[0])
    return result


def tail_pets():
    return [i for i, row in PETS.items() if row.get("tail")]


ST = {
    n: i
    for i, n in enumerate(
        [
            "麻痹",
            "中毒",
            "烧伤",
            "_3",
            "寄生",
            "冻伤",
            "害怕",
            "疲惫",
            "睡眠",
            "石化",
            "混乱",
            "衰弱",
            "山神守护",
            "易燃",
            "狂暴",
            "冰封",
            "流血",
            "_17",
            "_18",
            "瘫痪",
            "失明",
            "异常免疫",
            "焚烬",
            "诅咒",
            "烈焰诅咒",
            "致命诅咒",
            "虚弱诅咒",
            "感染",
            "束缚",
            "失神",
            "沉默",
            "臣服",
            "凝滞",
            "星赐",
            "星哲",
            "超频",
            "沸涌",
            "砥砺",
            "星赎",
            "神游",
            "空定",
            "狂信",
            "雷解",
            "渐冻",
            "魇昧",
        ]
    )
}
ST_CLASS = {
    name: group
    for group, labels in (
        ("控制", "麻痹 害怕 疲惫 睡眠 石化 冰封 瘫痪 焚烬 诅咒 感染 神游 空定 狂信"),
        ("弱化", "中毒 烧伤 寄生 冻伤 混乱 衰弱 易燃 流血 失明 束缚 失神 沉默 臣服 凝滞 沸涌 魇昧"),
    )
    for name in labels.split()
}


def _numbered(start, labels):
    return {name: k for k, name in enumerate(labels.split(), start)}


# The low byte encodes the trait category, the next byte its element,
# status or stat. The independent special trait uses a 16-bit payload.
TRAITS = (
    _numbered(2, "精准 会心 坚硬 回避 顽强 瞬杀 回神")
    | _numbered(12, "吸收 虚无 强攻 强念 免爆 强袭 精神")
    | _numbered(21, "反弹 吸血")
    | {"乱舞": 0}
)
for _code, _labels, _parameters in (
    (1, "叶绿 流水 炎火 飞空 蓄电 机能 碎裂 平衡 冰霜 魔幻 战意 光环 黑夜 奇异 威严", range(1, 16)),
    (9, "带电 高热 冰冷 阴森", (0, 2, 5, 6)),
    (10, "反抗 反驳 忽略 草率 慌张", range(5)),
    (11, "反击 抵抗 反攻 坚韧 借风", range(5)),
    (19, "颤栗 静电", (6, 0)),
    (20, "火热 极寒", (2, 5)),
):
    TRAITS.update({n: _code | (v << 8) for n, v in zip(_labels.split(), _parameters, strict=True)})
TZ = _numbered(401, "重伤 绝命 切割 守护 偷袭 抵挡") | {"净化": 408, "强化": 410}
for _code, _labels in (
    (407, "灼热 霜袭 毒攻 残忍 恐惧 困顿 操控 落石"),
    (409, "灼烧 霜冻 毒伤 致麻 胆怯 睡意 致疲 致石"),
):
    TZ.update(
        {
            n: _code | (v << 16)
            for n, v in zip(_labels.split(), (2, 5, 1, 0, 6, 8, 7, 9), strict=True)
        }
    )
GEMS = _numbered(1, "冻伤 烧伤 中毒 速度 攻击 特攻 防御 特防 固伤 暴击 疲惫 麻痹 威力") | _numbered(
    101,
    "活力维持 活力消耗 活力恢复 追命 逆命 绝命 失明 失神 冰封 焚烬 疾风 迅雷 真伤 真目 "
    "强能 感染 竭力 爆伤 秘咒 失力 活力保留 护盾回溯 护罩回溯",
)

STONE0 = -20000
PERFECT = ("普通", "专属", "攻击", "防御", "特攻", "特防", "速度", "命中")
_TYPE_NAMES = dict(TYPES)
STONES = {
    (_TYPE_NAMES[m["type"]], m["level"]): m for m in ROSTER["stones"] if m["type"] in _TYPE_NAMES
}
STONE_TYPES = tuple(sorted({t for t, _ in STONES}))
_STONE_BY_ID = {m["id"]: m for m in ROSTER["stones"]}


def stone(element, level="S", cat="物理", perfect=0):
    kind = {"物理": 0, "特殊": 8}[cat]
    bonus = PERFECT.index(perfect) if isinstance(perfect, str) else int(perfect)
    if not 0 <= bonus < 8:
        raise ValueError("Invalid hidden stone effect")
    return STONE0 - (16 * STONES[element, level]["id"] + kind + bonus)


def is_stone(move):
    return move < STONE0


def move_name(move):
    move = int(move)
    if is_stone(move):
        index, bits = divmod(STONE0 - move, 16)
        cat = "特殊" if bits & 8 else "物理"
        suffix = "·完美" + PERFECT[bits & 7] if bits & 7 else ""
        return f"{_STONE_BY_ID[index]['name']}（{cat}{suffix}）"
    return SKILL_NAMES.get(move, f"#{move}") if move else ""


def learnable(pet, adv=0):
    p = PETS[pet]
    return tuple(p.get(k, []) + (p.get(k + "_adv", []) if adv else []) for k in ("learn", "fifths"))


def default_moves(pet, adv=0):
    p = PETS[pet]
    return list((adv and p.get("skills_adv")) or p["skills"])


def to_move(pet, choice, adv=0):
    if not isinstance(choice, str) or choice.lstrip("-").isdigit():
        return int(choice or 0)
    if "石-" in choice or "石之力-" in choice:
        kind, *args = choice.split("-")
        return stone(kind.removesuffix("石之力").removesuffix("石"), *args)
    matches = [k for group in learnable(pet, adv) for k in group if SKILL_NAMES.get(k) == choice]
    if len(matches) != 1:
        raise ValueError(f"Move {choice!r} requires a unique learnable ID for {pet}")
    return matches[0]


def check_moves(pet, skills, adv=0):
    """Return the first loadout violation, or an empty string for a legal choice."""
    skills = list(map(int, skills))
    if len(skills) > 5:
        return "At most five moves are allowed"
    active = [k for k in skills if k]
    if any(k not in SKILL_INDEX for k in active):
        return "Unknown move ID"
    if len(set(active)) != len(active):
        return "Duplicate move"
    if sum(is_stone(k) for k in active) > 1:
        return "Only one stone is allowed"
    regular, fifth = learnable(pet, adv) if pet and pet in PETS else ((), ())
    if regular:
        for i, k in enumerate(skills):
            if not k or -109 < k < 0:
                continue
            if is_stone(k):
                if i == 4:
                    return "Stones cannot occupy the fifth slot"
            elif k not in (regular if i < 4 else fifth) or k in (fifth if i < 4 else regular):
                return f"Move {k} cannot be assigned to slot {i + 1} for species {pet}"
    return ""
