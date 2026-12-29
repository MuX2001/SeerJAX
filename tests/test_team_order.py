"""GPU regression for the short stable shuffle used after team selection."""

from itertools import permutations, product

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from seerjax.engine.sampling import _rank_order
from seerjax.hardware import cuda_device


@pytest.mark.parametrize("size", range(1, 7))
def test_team_order_matches_stable_sort(size):
    device = cuda_device()
    # Include every distinct order, ties, and the -1 key used for a fixed lead.
    rows = list(permutations(range(size))) + list(product((-1.0, 0.0, 0.5, 0.75), repeat=size))
    keys = jnp.asarray(rows, dtype=jnp.float32, device=device)
    seats = jnp.stack((keys, keys[:, ::-1]), axis=1)
    order = jax.jit(jax.vmap(_rank_order))(seats)
    assert order.devices() == {device}
    assert order.dtype == jnp.int32
    np.testing.assert_array_equal(order, jnp.argsort(seats, axis=-1, stable=True))
