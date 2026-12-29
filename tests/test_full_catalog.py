"""Pinned OpenSeer panel, placement, and privacy invariants on CUDA."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from seerjax.data.paths import JAX_DATA


@pytest.fixture(scope="module")
def snapshot():
    path = JAX_DATA / "openseer-9417bbca"
    if not (path / "manifest.json").is_file():
        pytest.skip("Requires frozen OpenSeer data")
    from seerjax.full import catalog, gear

    return catalog, gear


def test_candidate_cross_product(snapshot):
    c, g = snapshot
    assert (len(c.PETS) - 1, len(c.SKILL_INDEX)) == (1953, 20417)
    assert (len(g.SUIT_INFO), len(g.TITLE_INFO), len(g.VISORS)) == (79, 91, 27)
    matrix = g.loadouts(
        [{"pet": 5000}, {"pet": 3432, "adv": 1, "tier": "顶配", "style": "特盾"}],
        g.META_SUITS[:2],
    )
    assert matrix.devices() == {jax.devices("cuda")[0]}
    assert matrix.shape == (2, 2, 36) and matrix.dtype == jnp.int32
    assert matrix[0, :, 6:12].tolist() == [
        [1135, 285, 416, 616, 416, 481],
        [1015, 375, 421, 706, 421, 526],
    ]
    assert matrix[1, 0, 6:12].tolist() == [1229, 522, 431, 231, 528, 492]
    assert matrix[1, :, 20:23].tolist() == [[1, 447, 812], [1, 462, 1006]]
    assert matrix[0, 0, 23:34].tolist() == [13, 6, 0, 13, 0, 14087, 4616, 2566, 2562, 2565, 2561]
    assert (matrix[:, 0, 23:] == matrix[:, 1, 23:]).all()


def test_move_stones_and_explicit_choices(snapshot):
    c, g = snapshot
    moves = c.default_moves(5000)
    stone = c.stone("火", "S", "特殊", 5)
    assert stone == -20253
    selected = [stone, *moves[1:]]
    result = g.loadout(5000, skills=selected, build={"gems": {moves[1]: "攻击"}})
    assert result[1:6].tolist() == selected and result[23:28].tolist() == [0, 5, 0, 0, 0]
    for illegal in (
        [*moves[:4], stone],
        [*moves[:4], moves[0]],
        [moves[-1]],
        [stone, c.stone("火")],
    ):
        with pytest.raises(ValueError):
            g.loadout(5000, skills=illegal)
    with pytest.raises(ValueError, match="awakening"):
        g.loadout(5000, adv=1)
    with pytest.raises(ValueError, match="outfit"):
        g.loadout(5000, suit=99999)


def test_opponent_knowledge(snapshot):
    c, _ = snapshot
    from seerjax.full.observations import observe

    layout = c.read("graph.json")["layout"]
    scenario = SimpleNamespace(program=SimpleNamespace(meta={"layout": layout}))
    side = layout["B"]["s"] + layout["Side"]["sizeof"]
    pet = layout["Pet"]
    at = side + layout["Side"]["pet"]
    stone = c.SKILL_INDEX[c.stone("火", "S", "特殊", 5)]
    raw = bytearray(layout["Env"]["sizeof"])

    def word(offset, value):
        raw[offset : offset + 2] = value.to_bytes(2, "little", signed=True)

    word(at + pet["def"], 1)
    word(at + pet["sm"], 2149)
    word(at + pet["trait"], 7)
    word(at + pet["sk"], stone)
    word(at + pet["sk"] + 2, 2)
    word(at + pet["v"] + 10, 10)
    word(at + pet["v"] + 12, 5)
    raw[at + pet["gem"]] = 13
    raw[at + pet["seen"]] = raw[at + pet["sk_seen"]] = 1
    raw[side + layout["Side"]["n"]] = 2
    raw[side + layout["Side"]["nfx"]] = 1
    timed = side + layout["Side"]["fx"]
    word(timed + layout["Timed"]["eid"], 5020)
    word(timed + layout["Timed"]["a"], 100)
    state = jnp.frombuffer(raw, jnp.uint32)
    obs = jax.jit(lambda x: observe(SimpleNamespace(scenario=scenario, raw=x)))(state)
    assert obs.sk_id[1, 0, 0, :2].tolist() == [stone, 2]
    assert obs.sk_id[0, 1, 0, :2].tolist() == [stone - 5, -1]
    assert obs.gem_id[1, 0, 0, 0] == 13 and (obs.gem_id[0, 1, 0] == -1).all()
    assert obs.pet_id[0, 1, 0, 3] == -1 and obs.pet_id[1, 0, 0, 3] == 112
    assert (obs.pet_id[0, 1, 1] == -1).all()
    assert obs.sm_cnt[0, 1, 0, 3:5].tolist() == [1.0, 0.0]
    assert obs.sm_cnt[1, 0, 0, 3:5].tolist() == [1.0, 0.5]
    assert obs.fx[0, 1, 0, 8] == 0 and obs.fx[1, 0, 0, 8] == 1


def test_potion_counter_owners(snapshot):
    _, g = snapshot
    from seerjax.engine.battle import start
    from seerjax.full.battle import _project
    from seerjax.full.scenario import from_warehouse

    scenario = from_warehouse([{"pet": 5000}], mode="unlimited", outfits=g.META_SUITS[:1])
    layout = scenario.program.meta["layout"]
    raw = bytearray(layout["Env"]["sizeof"])
    side, fx = layout["Side"], layout["Timed"]

    def mark(player, code, turns, parameter=0, *, who=0, flags=0):
        base = layout["B"]["s"] + player * side["sizeof"]
        offset = base + side["fx"] + raw[base + side["nfx"]] * fx["sizeof"]
        raw[base + side["nfx"]] += 1
        for name, value in (("eid", code), ("a", parameter)):
            k = offset + fx[name]
            raw[k : k + 2] = value.to_bytes(2, "little")
        raw[offset + fx["turns"]] = turns & 255
        raw[offset + fx["who"]] = who & 255
        raw[offset + fx["fl"]] = flags

    mark(0, 5203, 7, 4)
    mark(1, 5203, 7, 5)
    mark(0, 69, 5, who=-1, flags=128)
    mark(0, 761, 2, 100, who=-1, flags=128)
    mark(0, 4406, 3)
    mark(0, 4524, 2, who=-1)
    mark(0, 4233, 1, 4)
    mark(0, 4703, 4, 50)
    mark(1, 5811, 5, who=-1)
    mark(1, 5813, -1)
    mark(1, 5621, 3)
    mark(1, 5125, 4, who=-1)
    mark(1, 5814, 1, who=1)
    mark(1, 69, 2, who=-1, flags=130)

    @jax.jit
    def project(words):
        return _project(start(jnp.uint32(73), scenario), words).effects

    values = project(jnp.frombuffer(raw, jnp.uint32))
    for key, expected in {
        "potion_backlash": [0, 5],
        "stop_healing": [0, 2],
        "less_heal": [4, 7],
        "drain_no_heal": [3, 0],
        "royal_suppress": [2, 0],
        "entry_buff": [1, 0],
        "potion_lock": [0, 5],
        "maze": [0, 1],
        "maze_end": [0, 0],
        "qiong": [0, 3],
        "guiling": [0, 4],
    }.items():
        assert values[:, scenario.book.slots[key]].tolist() == expected, key
