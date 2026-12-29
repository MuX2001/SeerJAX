"""Prepare 6v6 teams and builds. Run this module to preview a preset team."""

import argparse
import hashlib
import json

import jax
import jax.numpy as jnp

from ..mechanics.pet_stats import STATS, preset_stats, resistance
from .catalog import LATEST
from .paths import ROOT
from .pet_pool import CONFIG, MODES, build_report

BUILDS = ROOT / "config/builds.json"
MARKS = ROOT / "config/mintmarks.json"
EXPERIMENTAL = ROOT / "config/pvp-6v6-experimental-pets.json"
POTION_PETS = ROOT / "config/pvp-6v6-potion-pets.json"
SPARRING = ROOT / "config/pvp-6v6-sparring.json"
SUITS = {"yingyi_caijue": "影翼裁决", "chenxi_zhixing": "晨曦之星战甲"}
TIERS = {"top": "顶配280", "paid": "普通氪金", "holy": "平民圣战"}


def _percentages(values):
    if any(type(v) is not int or v < 0 for v in values) or sum(values) != 100:
        raise ValueError("Probabilities must be nonnegative integer percentages totaling 100")


def _marks(table):
    if tuple(table["stats"]) != STATS:
        raise ValueError("Unexpected mintmark stat order")
    bonuses = {}
    for key, (name, total, values) in table["marks"].items():
        if sum(values) != total or any(type(v) is not int or v < 0 for v in values):
            raise ValueError(f"Invalid mintmark attributes for {name}")
        if len(values) != len(STATS):
            raise ValueError(f"Expected six attributes for {name}")
        bonuses[key] = values
    for role, tiers in table["sets"].items():
        if set(tiers) != set(TIERS):
            raise ValueError(f"Missing investment tier for {role}")
        for tier, ids in tiers.items():
            entries = [table["marks"][str(i)] for i in ids]
            if len(entries) != 3:
                raise ValueError("Each build requires three marks")
            for name, total, _ in entries:
                if (
                    (tier == "top" and total != 280)
                    or (tier == "paid" and not 255 <= total <= 265)
                    or (tier == "holy" and not name.startswith("圣战之"))
                ):
                    raise ValueError(f"Wrong mark {name} for {tier}")
    return bonuses


def _variants(data, builds):
    """Validate each configured skill, soul and build variant against the catalog."""
    kits = {}
    for mid in map(int, builds["profiles"]):
        options = kits[mid] = []
        key = str(mid)
        pet, profile = data["pets"][key], builds["profiles"][key]
        if profile["name"] != pet["name"]:
            raise ValueError(f"Catalog name mismatch for {mid}")
        kit = builds["loadouts"][key]
        soul, moves = kit["soul"], kit["moves"]
        if soul not in pet["soulmarks"]:
            raise ValueError(f"Unknown soul for {mid}")
        if "fifth_skills" not in pet:
            raise ValueError(
                "Refresh the catalog with python -m seerjax.data.catalog for skill slots"
            )
        fifths = set(pet["fifth_skills"])
        variants = profile["variants"]
        _percentages([v[0] for v in variants])
        for weight, spread, role, trait, primary, secondary in variants:
            chosen = profile.get("variant_moves", {}).get(spread, moves)
            if (
                len(chosen) != 5
                or len(set(chosen)) != 5
                or not set(chosen) <= set(pet["skills"])
                or chosen[-1] not in fifths
                or fifths.intersection(chosen[:-1])
            ):
                raise ValueError(f"Invalid regular or fifth skill for {mid}")
            option = {
                "id": mid,
                "name": pet["name"],
                "soul": soul,
                "moveIds": chosen,
                "weight": weight,
                "role": role,
                "spread": spread,
                "trait": trait,
                "characteristic": builds["traits"][trait],
                "primaryRes": primary,
                "secondaryRes": secondary,
            }
            if kit.get("swap_first_two"):
                first, second, *rest = chosen
                option["weight"] /= 2
                options.append({**option, "moveIds": [second, first, *rest]})
            options.append(option)
    return kits


def _presets(data, builds, marks, suits, kits, sparring):
    defaults = builds["preset"]
    bonuses = _marks(marks)
    specs = []
    for suit, ids in suits.items():
        for mid in [*ids, *sparring]:
            for kit in kits[mid]:
                spread = kit["spread"]
                nature, evs = builds["spreads"][spread]
                if (
                    set(evs) - set(STATS)
                    or any(type(v) is not int or not 0 <= v <= 255 for v in evs.values())
                    or sum(evs.values()) > 510
                ):
                    raise ValueError(f"Invalid EVs for {spread}")
                for tier, mark_ids in marks["sets"][kit["role"]].items():
                    spec = {
                        **kit,
                        "suit": suit,
                        "tier": tier,
                        "title": defaults["title"],
                        "goggles": defaults["goggles"],
                        "evs": evs,
                        "natureId": nature,
                        "mintmarkIds": mark_ids,
                        "marks": [marks["marks"][str(i)][0] for i in mark_ids],
                    }
                    specs.append(spec)
    # Materialize the serializable loadout catalog once. Resets only index CUDA tables.
    rows, spreads = jax.device_get(preset_stats(specs, data["pets"], builds["profiles"], bonuses))
    options = {}
    for spec, row, spread in zip(specs, rows.tolist(), spreads.tolist(), strict=True):
        spec["stats"] = dict(zip(STATS, row, strict=True))
        spec["evs"] = {k: v for k, v in zip(STATS, spread, strict=True) if v}
        spec["resistance"] = resistance(spec)
        suit = spec["suit"]
        group = ("sparring", suit) if spec["id"] in sparring else suit
        key = (group, spec["tier"], spec["id"])
        options.setdefault(key, []).append(spec)
    return options


def _supplemental(suits, builds, experimental, opponents):
    """Reserve shared species for the opponent without duplicating their builds."""
    if experimental.keys() & opponents.keys():
        raise ValueError("An experimental pet cannot also be a sparring opponent")
    hashes = {}
    for key, row in (experimental | opponents).items():
        mid = int(key)
        if key in opponents and row.get("reuse") == "recommended":
            if row["name"] != builds["profiles"].get(key, {}).get("name"):
                raise ValueError(f"Conflicting shared kit for {key}")
            for ids in suits.values():
                if mid in ids:
                    ids.remove(mid)
            continue
        if key in builds["profiles"] or str(mid) != key:
            raise ValueError(f"Invalid supplemental species {key}")
        hashes[mid] = row["soul_hash"]
        builds["loadouts"][key] = row["kit"]
        builds["profiles"][key] = {"name": row["name"], "variants": [row["variant"]]}
        if key not in opponents:
            suits["chenxi_zhixing"].append(mid)
    return tuple(map(int, opponents)), hashes


def prepare(
    *,
    mode="ranked",
    catalog=LATEST,
    config=CONFIG,
    builds=BUILDS,
    marks=MARKS,
    now=None,
    experimental_pets=False,
    potion_pets=False,
    warehouse=False,
    sparring=False,
):
    """Verify every reachable combination before sampling or policy selection."""
    experimental = json.loads(EXPERIMENTAL.read_bytes()) if experimental_pets else {}
    potion_kits = json.loads(POTION_PETS.read_bytes()) if potion_pets else {}
    experimental.update(potion_kits)
    opponents = json.loads(SPARRING.read_bytes()) if sparring else {}
    if sparring and not opponents:
        raise ValueError("Empty sparring pool")
    report = build_report(
        mode=mode,
        catalog=catalog,
        config=config,
        now=now,
        supplemental=map(int, experimental.keys() | opponents.keys()),
    )
    raw = catalog.read_bytes()
    if hashlib.sha256(raw).hexdigest() != report["catalog_sha256"]:
        raise ValueError("Catalog changed during preparation. Pin a snapshot.")
    builds = json.loads(builds.read_bytes())
    suits = report["recommendations"]["suits"]
    data = json.loads(raw)
    opponents, hashes = _supplemental(suits, builds, experimental, opponents)
    if potion_pets:
        # These kits are available with either preset suit.
        suits["yingyi_caijue"].extend(map(int, potion_kits))
    if (
        set(suits) != set(SUITS)
        or set(builds["suit_weights"]) != set(SUITS)
        or set(builds["tier_weights"]) != set(TIERS)
    ):
        raise ValueError("Expected both suits and all three tiers")
    _percentages(builds["suit_weights"].values())
    _percentages(builds["tier_weights"].values())
    pool_ids = {str(mid) for ids in suits.values() for mid in ids}
    if pool_ids.union(map(str, opponents)) != builds["profiles"].keys():
        raise ValueError("Every species in the pet pool must have a build profile")
    if builds["loadouts"].keys() != builds["profiles"].keys():
        raise ValueError("Every build profile needs one loadout")
    kits = _variants(data, builds)
    mark_data = marks.read_bytes()
    if warehouse:
        # Recommendations define the roster. In MatchEnv the suit is
        # chosen *after* the pets, so each kit needs both complete panels.
        roster = sorted(set().union(*suits.values()))
        suits = {s: roster for s in SUITS}
    by_key = _presets(data, builds, json.loads(mark_data), suits, kits, opponents)
    stats_info = {"sha256": hashlib.sha256(mark_data).hexdigest()}
    if warehouse:
        stats_info["warehouse_suits"] = list(suits)
    stats_info["source"] = "preset"
    if sparring:
        stats_info["sparring"] = {"seat": "B", "species_ids": list(opponents)}
    fingerprint = hashlib.sha256(
        json.dumps([report, builds, stats_info], sort_keys=True).encode()
    ).hexdigest()
    return {
        "report": report,
        "options": by_key,
        "kits": kits,
        "supplemental_hashes": hashes,
        "pet_stats": stats_info,
        "suits": builds["suit_weights"],
        "tiers": builds["tier_weights"],
        "version": fingerprint,
    }


def preview(*, seed, mode, suit, tier, sparring=False):
    """Preview the recommended side or the sparring team using the CUDA sampler."""
    from ..pvp_6v6 import Library, Match, compile_scenario

    match = Match(
        mode=mode,
        sparring=sparring,
        suits=(suit, suit) if suit else None,
        tiers=(tier, tier) if tier else None,
    )
    library = Library(match)
    scenario = compile_scenario(library)
    indices = jax.jit(scenario.pool.sample)(jnp.uint32(seed))
    seat = 1 if sparring else 0
    members = [library.payload["fighters"][i] for i in jax.device_get(indices[seat]).tolist()]
    return {
        "version": library.pool["version"],
        "mode": mode,
        "seed": seed,
        "suit": members[0]["suit"],
        "tier": members[0]["tier"],
        "members": members,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=MODES, default="ranked")
    parser.add_argument("--suit", choices=SUITS)
    parser.add_argument("--tier", choices=TIERS)
    parser.add_argument(
        "--sparring", action="store_true", help="Preview the sparring team on side B"
    )
    print(json.dumps(preview(**vars(parser.parse_args())), ensure_ascii=False, indent=2))
