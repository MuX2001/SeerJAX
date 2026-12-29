"""Compile element matchups and same-type attack bonuses from the public type table."""

import jax
import jax.numpy as jnp

from ..hardware import cuda_device


@jax.jit
def _matrix(types, chart):
    def combine(x, y):
        divisor = jnp.where((x == 0) | (y == 0), 4, 2)
        return jnp.where((x == 2) & (y == 2), 4.0, (x + y) / divisor)

    # A single type is encoded by a repeated index. Keep the single/single
    # case separate because two super-effective hits would otherwise stack.
    a, b = types[:, 0, None], types[:, 1, None]
    x, y = a.T, b.T
    ax, ay = chart[a, x], chart[a, y]
    single = jnp.where(x == y, ax, combine(ax, ay))
    dual = (combine(ax, chart[b, x]) + combine(ay, chart[b, y])) / 2
    stab = jnp.eye(len(types), dtype=bool) | ((a == b) & ((a == x) | (a == y)))
    return jnp.stack((jnp.where(a == b, single, dual), jnp.where(stab, 1.5, 1.0)), axis=-1)


def type_matchups(data):
    kinds = {r["id"]: r["en"] for r in data["types"]}
    relations = {
        (r["type"], e["type"]): e["multiple"] for r in data["relations"] for e in r["Opponent"]
    }
    elements = set(data["elements"].values()) | {m["type"] for m in data["moves"]}
    if any(eid == 2581 for m in data["moves"] for eid, _ in m["effects"]):
        elements.update((74, 78))
    elements.update(data.get("extra_elements", ()))
    used = sorted(elements)
    if any(not 1 <= len(kinds[i]) <= 2 for i in used):
        raise ValueError("unsupported element combination")
    names = sorted({name for i in used for name in kinds[i]})
    index = {name: i for i, name in enumerate(names)}
    pairs = [(index[kinds[i][0]], index[kinds[i][-1]]) for i in used]
    chart = [[relations[a, b] for b in names] for a in names]
    device = cuda_device()
    return used, _matrix(
        jnp.asarray(pairs, jnp.int32, device=device),
        jnp.asarray(chart, jnp.float32, device=device),
    )
