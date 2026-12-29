"""Opt-in sync of ordered effect arguments for every configured build variant."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.request import urlopen

from .catalog import BASE, STORE, collect, fetch, read_snapshot
from .paths import ROOT
from .team_building import prepare

SCHEMA = "seerjax-effects-1"
DIRECTORY = STORE.parent / "effects"
LOCK = ROOT / "config/effects.lock.json"


def bindings(pool):
    pets = {}
    for options in pool["kits"].values():
        for opt in options:
            key = str(opt["id"])
            pet = pets.setdefault(key, {"name": opt["name"], "soul": opt["soul"], "loadouts": []})
            if (opt["name"], opt["soul"]) != (pet["name"], pet["soul"]):
                raise ValueError(f"conflicting variants for {key}")
            if opt["moveIds"] not in pet["loadouts"]:
                pet["loadouts"].append(opt["moveIds"])
    return pets


def _get(resource):
    for attempt in range(3):
        time.sleep(0.12)
        try:
            with urlopen(f"{BASE}/{resource}", timeout=25) as response:
                row = json.load(response)
            if str(row["id"]) != resource.split("/")[-1]:
                raise ValueError(f"wrong record for {resource}")
            return row
        except OSError as exc:
            if attempt == 2 or (isinstance(exc, HTTPError) and exc.code < 500):
                raise
            time.sleep(2**attempt)


def skill_record(row):
    return {
        k: row[k]
        for k in (
            "name",
            "hash",
            "power",
            "max_pp",
            "priority",
            "accuracy",
            "crit_rate",
            "must_hit",
            "atk_num",
        )
    } | {
        "category": row["category"]["id"],
        "type": row["type"]["id"],
        "effects": [[e["effect"]["id"], e["args"]] for e in row["skill_effect"]],
    }


def download():
    pool = prepare()
    pets = bindings(pool)
    skill_ids = sorted({i for p in pets.values() for kit in p["loadouts"] for i in kit})
    souls = sorted({p["soul"] for p in pets.values()})
    skills, marks = {}, {}
    with ThreadPoolExecutor(max_workers=2) as workers:
        for row in workers.map(_get, [f"skill/{i}" for i in skill_ids]):
            if row["friend_skill_effect"] or row["hide_effect"]:
                raise ValueError(f"additional effect channels on skill {row['id']}")
            skills[str(row["id"])] = skill_record(row)
        for row in workers.map(_get, [f"soulmark/{i}" for i in souls]):
            link = row["effect"]
            marks[str(row["id"])] = {
                "hash": row["hash"],
                "pets": sorted(p["id"] for p in row["pet"]),
                "eid": link["effect"]["id"] if link else None,
                "args": link["effect_args"] if link else None,
            }
    version, types = collect("skill_effect_type", fetch)
    requested = {i for m in skills.values() for i, _ in m["effects"]}
    return {
        "schema": SCHEMA,
        "source": BASE,
        "catalog": pool["report"]["catalog_sha256"],
        "type_revision": version,
        "pets": pets,
        "skills": skills,
        "souls": marks,
        "types": {
            str(i): {
                "width": types[i]["args_num"],
                "hash": types[i]["hash"],
                "info": types[i]["info"],
            }
            for i in requested
        },
    }


def width_errors(lib):
    """Keep raw disagreements in the snapshot. The compiler rejects these moves."""
    return {
        int(mid): [i for i, args in m["effects"] if len(args) != lib["types"][str(i)]["width"]]
        for mid, m in lib["skills"].items()
        if any(len(args) != lib["types"][str(i)]["width"] for i, args in m["effects"])
    }


def validate(lib):
    if lib["schema"] != SCHEMA or lib["source"] != BASE:
        raise ValueError("unknown effect library or source")
    moves, effects, souls = set(), set(), set()
    for key, pet in lib["pets"].items():
        soul = str(pet["soul"])
        if int(key) not in lib["souls"][soul]["pets"] or not pet["loadouts"]:
            raise ValueError(f"invalid soul binding or missing loadout for {key}")
        souls.add(soul)
        for kit in pet["loadouts"]:
            if (
                len(kit) != 5
                or len(set(kit)) != 5
                or any(type(n) is not int or n <= 0 for n in kit)
            ):
                raise ValueError(f"invalid skill slots for {key}")
            moves.update(map(str, kit))
    for mid, skill in lib["skills"].items():
        for effect, args in skill["effects"]:
            if type(effect) is not int or effect <= 0 or str(effect) not in lib["types"]:
                raise ValueError(f"unknown effect on {mid}")
            width = lib["types"][str(effect)]["width"]
            if (
                type(width) is not int
                or not isinstance(args, list)
                or width < 0
                or any(type(x) is not int or not -(2**31) <= x < 2**31 for x in args)
            ):
                raise ValueError(f"bad arguments for effect {effect} on {mid}")
            effects.add(str(effect))
    if (
        not moves
        or moves != lib["skills"].keys()
        or effects != lib["types"].keys()
        or souls != lib["souls"].keys()
    ):
        raise ValueError("incomplete or extraneous library entries")


def save(lib, directory=DIRECTORY):
    validate(lib)
    return snapshot(lib, directory)


def snapshot(lib, directory):
    content = json.dumps(lib, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(content).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, delete=False) as f:
        f.write(content)
    Path(f.name).replace(directory / f"{digest}.json")
    return digest


def load(digest=None, directory=DIRECTORY):
    if digest is None:
        digest = json.loads(LOCK.read_bytes())["sha256"]
    lib = read_snapshot(directory, digest)
    validate(lib)
    return lib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sync",
        action="store_true",
        help="fetch a new snapshot without changing the pinned version",
    )
    args = parser.parse_args()
    if args.sync:
        print(json.dumps({"sha256": save(download())}))
    else:
        data = load()
        print(json.dumps({k: len(data[k]) for k in ("pets", "skills", "types", "souls")}))


if __name__ == "__main__":
    main()
