"""Optional seeded warehouse variants. Combat always starts from locked specs."""

import json

import jax
import pytest

from seerjax.data.paths import JAX_DATA


@pytest.fixture(scope="module")
def api():
    if not (JAX_DATA / "openseer-9417bbca" / "manifest.json").is_file():
        pytest.skip("Requires frozen OpenSeer data")
    from seerjax.full import catalog, gear, variants

    return catalog, gear, variants


def test_individual_generators_and_constraints(api):
    c, g, v = api
    key = jax.random.key(349)
    stone = v.random_stone(5000, key)
    assert c.is_stone(stone) and stone in c.SKILL_INDEX
    assert stone == v.random_stone(5000, 349)
    skills = v.random_moves(5000, key, stones=1, wild=1)
    assert sum(map(c.is_stone, skills)) == 1
    assert not c.check_moves(5000, skills)
    assert not c.is_stone(skills[-1])
    for wild in (0, 1):
        gems = v.random_gems(5000, skills, key, wild=wild)
        assert len(gems) == 3 and set(gems) <= set(skills[:4])
        assert not any(map(c.is_stone, gems))
        assert set(gems.values()) <= set(c.GEMS)
    res = v.random_res(key)
    assert sum(g.res_cost(x) for x in res.values()) <= 200
    assert [c.ST_CLASS[n] for n in res] == ["控制"] * 3 + ["弱化"] * 3
    build = v.random_build(5000, key, tiers=(0, 1, 0), moves=1, vary=1)
    assert build["tier"] == "高配"
    assert g.loadout(5000, build).shape == (36,)
    explicit = v.warehouse([(5000, build)], variants=5)
    assert len(explicit) == 1 and explicit[0]["tier"] == "高配"
    assert (g.loadouts(explicit)[0, 0] == g.loadout(5000, build)).all()
    with pytest.raises(ValueError, match="probabilities"):
        v.random_moves(5000, key, stones=1.1)
    with pytest.raises(ValueError, match="weights"):
        v.warehouse([5000], tiers=(0, 0, 0))


def test_manual_file_is_private_and_replayable(api, tmp_path):
    c, g, v = api
    path = tmp_path / "my_builds.json"
    moves = c.default_moves(5000)
    locked = {
        "trait": "精准",
        "skills": moves,
        "iv": {"速度": 0},
        "status_res": {"睡眠": 55},
        "gems": {moves[0]: "威力"},
    }
    path.write_text(json.dumps({"圣灵谱尼": locked, "_notes": "example"}))
    pets = [5000, 3432, (4930, {"nature": "认真"})]

    def get(key):
        return v.warehouse(
            pets, manual=path, key=key, variants=4, awakened=True, tiers=(0, 0, 1), vary=1, moves=1
        )

    box = get(18)
    assert box == get(18) and box != get(19)
    assert len(box) == 13 and [r["adv"] for r in box[8:12]] == [1] * 4
    assert box[-1]["build"]["nature"] == "认真"
    for row in box[:4]:
        b = row["build"]
        assert tuple(moves) == b["skills"] and b["trait"] == "精准"
        assert b["iv"]["速度"] == 0 and b["status_res"]["睡眠"] == 55
    with pytest.raises(TypeError):
        box[0]["build"]["iv"]["速度"] = 1
    panels = g.loadouts(box, g.META_SUITS[:2])
    assert panels.devices() == {jax.devices("cuda")[0]}
    assert panels.shape == (13, 2, 36)
    assert (panels[:4, :, 18] == c.TRAITS["精准"]).all()
    assert (panels[:4, :, 23] == c.GEMS["威力"]).all()
    with pytest.raises(ValueError, match="Duplicate"):
        v.warehouse([5000], manual={5000: {"skills": [moves[0]] * 2}})


def test_all_species_and_awakened_choices(api):
    c, g, v = api
    rows = v.warehouse(
        list(c.PETS.keys() - {0}),
        key=992,
        variants=2,
        tiers=(0.5, 0.3, 0.2),
        vary=1,
        moves=1,
        wild=0.5,
        awakened=True,
    )
    assert len(rows) == 2 * (1953 + 29)
    counts = {tier: 0 for tier in g.TIERS}
    for row in rows[1::2]:
        b, pet, adv = row["build"], row["pet"], row["adv"]
        skills = b["skills_adv" if adv else "skills"]
        assert not c.check_moves(pet, skills, adv)
        assert not g.check_marks(b["marks"], pet)
        assert sum(g.res_cost(x) for x in b["status_res"].values()) <= 200
        assert len(b["gems"]) <= 3 and set(b["gems"]) <= set(skills[:4])
        assert not any(map(c.is_stone, b["gems"]))
        counts[row["tier"]] += 1
    for p, tier in zip((0.5, 0.3, 0.2), g.TIERS, strict=True):
        assert abs(counts[tier] / (len(rows) // 2) - p) < 0.05
    assert g.loadouts(rows, g.META_SUITS[:1]).shape == (len(rows), 1, 36)


def test_policy_selects_from_locked_rows(api):
    from seerjax.engine import bp
    from seerjax.full import scenario

    c, g, v = api
    limited = set().union(*(ids for _, ids in c.POOLS.values()))
    ids = [pet for pet in c.implemented() if pet not in limited][:6]
    options = v.warehouse(ids, key=73, variants=2, moves=1)
    game = scenario.from_warehouse(options, outfits=g.META_SUITS[:2])
    pool = game.pool
    chosen = bp.step(bp.start(pool), jax.numpy.array([0, 1]), pool)
    # Both builds of this species share the same ranked quota, independently per seat.
    assert not bp.mask(chosen, pool)[:, :2].any()
    expected = g.loadouts(options, g.META_SUITS[:2])
    assert (expected == game.specs[pool.box.builds[0]]).all()
