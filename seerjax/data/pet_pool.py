"""Compute species weights from preset suit nominations and manual overrides."""

import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .catalog import LATEST
from .paths import ROOT

CONFIG = ROOT / "config/pet-pool.json"
MODES = ("ranked", "unlimited")


def _weight(x):
    if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
        raise ValueError(f"Expected finite nonnegative weight, got {x!r}")
    return x


def priorities(catalog, mode, policy, now, recommendations, *, supplemental=()):
    """Apply pool caps after overrides so banned species always have zero weight."""
    if catalog["schema"] != "seerjax-catalog-1" or mode not in MODES:
        raise ValueError("Invalid catalog or mode")
    ranked = mode == "ranked"
    if ranked and not datetime.fromisoformat(catalog["start"]) <= now < datetime.fromisoformat(
        catalog["end"]
    ):
        raise ValueError("Ranked pool is outside its validity period. Refresh the catalog.")
    suits = {}
    per_mention = _weight(recommendations["weight_per_mention"])
    for suit, ids in recommendations["suits"].items():
        if len(set(ids)) != len(ids) or any(type(mid) is not int for mid in ids):
            raise ValueError(f"Expected unique integer IDs for {suit}")
        for mid in ids:
            suits.setdefault(mid, []).append(suit)
    manual = {}
    for key, adjust in policy["overrides"].items():
        if str(int(key)) != key or set(adjust) not in ({"weight"}, {"factor"}):
            raise ValueError(f"{key}: specify one weight or factor")
        manual[int(key)] = adjust
    rows = []
    extras = set(supplemental)
    for mid in manual.keys() | suits.keys() | extras:
        pet = catalog["pets"].get(str(mid))
        if pet is None:
            raise ValueError(f"Unknown pet {mid}. Refresh the catalog.")
        cap = pet["cap"] if ranked else None
        mentions = 1 if mid in extras else len(suits.get(mid, []))
        base = 0 if cap == 0 else per_mention * mentions
        rule = manual.get(mid, {})
        if "factor" in rule and not mentions:
            raise ValueError(f"No nomination for {mid}. Use an absolute weight.")
        score = (
            _weight(rule["weight"]) if "weight" in rule else base * _weight(rule.get("factor", 1))
        )
        rows.append(
            {
                "id": mid,
                "name": pet["name"],
                "suits": suits.get(mid, []),
                "pool": pet["pool"] if ranked else None,
                "cap": cap,
                "base": base,
                "override": rule,
                "weight": 0 if cap == 0 else _weight(score),
            }
        )
    return sorted(rows, key=lambda r: (-r["weight"], r["id"]))


def build_report(*, mode="ranked", config=CONFIG, catalog=LATEST, now=None, supplemental=()):
    if mode not in MODES:
        raise ValueError(f"Unknown PvP mode {mode!r}")
    now = now or datetime.now(ZoneInfo("Asia/Shanghai"))
    raw = catalog.read_bytes()
    data = json.loads(raw)
    policy = json.loads(config.read_bytes())
    recommendations = policy["recommendations"]
    rows = priorities(data, mode, policy[mode], now, recommendations, supplemental=supplemental)
    return {
        "schema": "seerjax-priorities-1",
        "mode": mode,
        "catalog_sha256": hashlib.sha256(raw).hexdigest(),
        "catalog_size": len(data["pets"]),
        "pool_window": [data["start"], data["end"]] if mode == "ranked" else None,
        "recommendations": recommendations,
        "policy": policy[mode],
        "exclusive_groups": policy["exclusive_groups"],
        "ranked": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="ranked")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--catalog", type=Path, default=LATEST)
    try:
        report = build_report(**vars(parser.parse_args()))
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
