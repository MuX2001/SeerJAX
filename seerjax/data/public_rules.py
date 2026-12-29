"""Public skills, elements and soul metadata for the pinned PvP rules."""

import argparse
import json
import time

from .catalog import BASE, STORE, collect, fetch, read_snapshot
from .effect_catalog import LOCK, skill_record, snapshot

DIRECTORY = STORE.parent / "public-rules"
SCHEMA = "seerjax-public-rules-1"


def download():
    def read(resource, offset):
        time.sleep(0.1)
        page = fetch(resource, offset)
        if resource == "skill":
            # Compress the records per page. Broken or special channels are excluded explicitly.
            for i, row in enumerate(page["results"]):
                try:
                    if row["friend_skill_effect"] or row["hide_effect"]:
                        raise ValueError("additional_effect_channel")
                    value = skill_record(row)
                except (KeyError, TypeError, ValueError):
                    value = {"unsupported": "nonstandard_skill_record"}
                page["results"][i] = {"id": row["id"], **value}
        return page

    versions = {}
    versions["skill"], skills = collect("skill", read)
    versions["skill_effect_type"], effects = collect("skill_effect_type", read)
    versions["element_type"], single = collect("element_type", read)
    versions["element_type_combination"], combos = collect("element_type_combination", read)
    types = [
        {
            "id": k,
            "en": [single[v["id"]]["name_en"] for v in (row["primary"], row["secondary"]) if v],
        }
        for k, row in combos.items()
    ]
    relations = [
        {
            "type": row["name_en"],
            "Opponent": [
                {"type": single[r["target_type"]["id"]]["name_en"], "multiple": r["multiple"]}
                for r in row["relations"]
            ],
        }
        for row in single.values()
    ]
    return {
        "schema": SCHEMA,
        "source": BASE,
        "versions": versions,
        "skills": skills,
        "widths": {k: r["args_num"] for k, r in effects.items()},
        "types": types,
        "relations": relations,
    }


def download_souls():
    # Independent resource: the user can refresh short descriptions without a skill sync.
    revision, rows = collect("soulmark", fetch)
    return {
        "schema": "seerjax-souls-1",
        "source": BASE,
        "revision": revision,
        "icons": [
            {
                "Id": mid,
                "petId": [p["id"] for p in m["pet"]],
                "tips": m["desc"],
                "isAdv": m["is_adv"],
                "hash": m["hash"],
            }
            for mid, m in rows.items()
            if m["pet"] and m["desc"]
        ],
    }


def load_souls(digest=None):
    rows = read_snapshot(DIRECTORY, digest or json.loads(LOCK.read_bytes())["souls_sha256"])
    if rows["schema"] != "seerjax-souls-1" or rows["source"] != BASE:
        raise ValueError("unknown soul metadata")
    return rows["icons"]


def load_public(digest=None):
    rules = read_snapshot(DIRECTORY, digest or json.loads(LOCK.read_bytes())["public_sha256"])
    if rules["schema"] != SCHEMA or rules["source"] != BASE:
        raise ValueError("unknown public metadata")
    return rules


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sync", action="store_true")
    parser.add_argument("--sync-souls", action="store_true")
    args = parser.parse_args()
    if args.sync_souls:
        print(json.dumps({"souls_sha256": snapshot(download_souls(), DIRECTORY)}))
    elif args.sync:
        print(json.dumps({"public_sha256": snapshot(download(), DIRECTORY)}))
    else:
        print(json.dumps(load_public()["versions"]))
