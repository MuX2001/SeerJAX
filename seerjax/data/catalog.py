"""Opt-in SeerAPI sync. Simulation and team selection read local snapshots only."""

import hashlib
import json
import os
import time
from datetime import UTC, datetime
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.request import urlopen

from .paths import JAX_DATA

BASE = "https://api.seerapi.com/v1"
STORE = JAX_DATA / "catalog"
LATEST = STORE / "latest.json"


def read_snapshot(directory, digest):
    """Verify the content address before using any metadata from the snapshot."""
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("invalid snapshot digest")
    raw = (directory / f"{digest}.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("snapshot digest mismatch")
    return json.loads(raw)


def load_pets(digest):
    return read_snapshot(STORE, digest)["pets"]


def fetch(resource, offset):
    url = f"{BASE}/{resource}?limit=200&offset={offset}&expand=true"
    for attempt in range(3):
        try:
            with urlopen(url, timeout=25) as response:
                return json.load(response)
        except OSError as exc:
            if attempt == 2 or (isinstance(exc, HTTPError) and exc.code < 500):
                raise
            time.sleep(2**attempt)


def collect(resource, read):
    """Reject partial pages, duplicate IDs and revisions changing mid-sync."""
    rows = {}
    page = read(resource, 0)
    total, version = page["count"], page["hash"]
    while True:
        if (total, version) != (page["count"], page["hash"]) or not page["results"]:
            raise ValueError(f"Incomplete or changing {resource} data")
        for row in page["results"]:
            key = row["id"]
            if type(key) is not int or key in rows:
                raise ValueError(f"Invalid or repeated {resource} ID {key}")
            rows[key] = row
        if not page["next"]:
            if len(rows) != total:
                raise ValueError(f"Expected {total} {resource} rows, got {len(rows)}")
            return version, rows
        if len(rows) >= total:
            raise ValueError(f"Unexpected trailing page in {resource}")
        page = read(resource, len(rows))


def download(read=fetch):
    pets_hash, pets = collect("pet", read)
    pools_hash, pools = collect("peak_pool", read)
    limits = {}
    periods = set()
    for pool in pools.values():
        cap = pool["count"]
        if type(cap) is not int or cap < 0:
            raise ValueError("Invalid competitive pool cap")
        periods.add((pool["start_time"], pool["end_time"]))
        for member in pool["pet"]:
            mid = member["id"]
            if mid not in pets or mid in limits:
                raise ValueError(f"Missing or overlapping pool member {mid}")
            limits[mid] = (pool["id"], cap)
    if len(periods) != 1:
        raise ValueError("Expected one common validity period for peak pools")
    start, end = periods.pop()
    if datetime.fromisoformat(start) >= datetime.fromisoformat(end):
        raise ValueError("Invalid pool dates")

    catalog = {}
    for mid, pet in pets.items():
        if mid <= 0 or not pet["name"].strip():
            raise ValueError(f"Invalid pet entry {mid}")
        pool, cap = limits.get(mid, (None, None))
        if pool != (pet["peak_pool"] or {}).get("id"):
            raise ValueError(f"Inconsistent peak pool for {mid}")
        catalog[str(mid)] = {
            "name": pet["name"],
            "stats": pet["base_stats"],
            "type": pet["type"]["id"],
            "skills": [s["skill"]["id"] for s in pet["skill"]],
            "fifth_skills": [s["skill"]["id"] for s in pet["skill"] if s["is_fifth"]],
            "soulmarks": [s["id"] for s in pet["soulmark"]],
            "pool": pool,
            "cap": cap,
            "hash": pet["hash"],
        }
    return {
        "schema": "seerjax-catalog-1",
        "source": BASE,
        "versions": {"pet": pets_hash, "peak_pool": pools_hash},
        "start": start,
        "end": end,
        "pets": catalog,
    }


def sync(store=STORE, read=fetch):
    """Keep immutable content-addressed versions. Advance latest only after validation."""
    catalog = download(read)
    data = json.dumps(catalog, ensure_ascii=False, sort_keys=True).encode()
    target = store / (hashlib.sha256(data).hexdigest() + ".json")
    latest = store / "latest.json"
    old = json.loads(latest.read_bytes())["pets"] if latest.exists() else {}
    store.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=store, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, target)
    link = store / f".latest-{os.getpid()}"
    link.symlink_to(target.name)
    link.replace(latest)
    pets = catalog["pets"]
    return {
        "snapshot": str(target),
        "count": len(pets),
        "added": len(pets.keys() - old.keys()),
        "removed": len(old.keys() - pets.keys()),
        "changed": sum(pets[k] != old[k] for k in old.keys() & pets.keys()),
        "versions": catalog["versions"],
        "start": catalog["start"],
        "end": catalog["end"],
        "synced_at": datetime.now(UTC).isoformat(),
    }


if __name__ == "__main__":
    print(json.dumps(sync(), indent=2))
