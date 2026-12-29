"""Stable rule identifiers and shared battle randomness."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

CALIBRATED = "calibrated-v1"
PVP_6V6 = "pvp-6v6-v1"


OPENSEER_REVISION = "9417bbcae01e0ecd09f126341796a0c12c3705bf"
ENGINES = ("seerjax-v1", "openseer-jax-v1")


@jax.tree_util.register_static
@dataclass(frozen=True)
class Engine:
    """Engine semantics are orthogonal to party size, equipment and team selection."""

    name: str
    openseer_extras: bool

    def __post_init__(self):
        if self.name not in ENGINES or type(self.openseer_extras) is not bool:
            raise ValueError("Invalid engine configuration")
        if not self.openseer and self.openseer_extras:
            raise ValueError("OpenSeer extras require openseer-jax-v1")

    @property
    def openseer(self):
        return self.name == "openseer-jax-v1"

    def describe(self):
        return {
            "name": self.name,
            "openseer_extras": self.openseer_extras,
            "reference_revision": OPENSEER_REVISION if self.openseer else None,
        }


NATIVE = Engine("seerjax-v1", False)
OPENSEER_CORE = Engine("openseer-jax-v1", False)
OPENSEER = Engine("openseer-jax-v1", True)


def potion_config(engine, size, item_count, pots):
    """Resolve the OpenSeer stock options without changing the native rules."""
    if not engine.openseer:
        if item_count is not None or pots is not None:
            raise ValueError("Potion stock options require --engine openseer-jax-v1")
        return {}
    if pots is None:
        pots = 2 if size == 6 else 0
    if item_count is None:
        item_count = 5 if size == 6 or pots else 0
    if type(item_count) is not int or not 0 <= item_count <= 99:
        raise ValueError("--items must be an integer in [0, 99]")
    if type(pots) is not int or pots not in (0, 1, 2):
        raise ValueError("--pots must be 0, 1 or 2")
    return {"item_count": item_count, "pots": pots}


def _splitmix(cursor):
    """SplitMix64 on CUDA. Keep the scan carry as two u32s under JAX's default dtype policy."""
    with jax.enable_x64():
        u64 = jnp.uint64
        word = (u64(cursor[0]) << u64(32)) | u64(cursor[1])
        word += u64(0x9E3779B97F4A7C15)
        mixed = (word ^ (word >> u64(30))) * u64(0xBF58476D1CE4E5B9)
        mixed = (mixed ^ (mixed >> u64(27))) * u64(0x94D049BB133111EB)
        mixed ^= mixed >> u64(31)

        def parts(x):
            return jnp.stack((jnp.uint32(x >> u64(32)), jnp.uint32(x)))

        return parts(word), parts(mixed)


def open_seed(seed):
    """The explicit-lineup begin(seed, host) stream uses mix(seed, 1)."""
    return _splitmix(jnp.stack((jnp.uint32(0), jnp.uint32(seed))))[1]


def open_draw(cursor):
    advanced, mixed = _splitmix(cursor)
    return advanced, mixed[0]


def draw(rng):
    """Exact battleRandom unsigned word before division by 2**32."""
    rng = rng + jnp.uint32(0x6D2B79F5)
    t = (rng ^ (rng >> 15)) * (rng | 1)
    t = t ^ (t + (t ^ (t >> 7)) * (t | 61))
    return rng, t ^ (t >> 14)


def bounded(word, upper):
    """Exact floor(word * upper / 2**32) for bounds up to 65535."""
    bound = jnp.asarray(upper, jnp.uint32)
    hi = (word >> 16) * bound + (((word & 65535) * bound) >> 16)
    return (hi >> 16).astype(jnp.int32)


def roll(word):
    return 217 + bounded(word, 39)
