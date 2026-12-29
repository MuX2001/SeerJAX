"""CUDA tables for native team sampling and OpenSeer warehouse choices."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from ..hardware import cuda_device
from . import bp
from .actions import OPEN_COUNT


def _rank_order(keys):
    """Stable permutation of each team's finite shuffle keys."""
    # Count smaller keys and break ties in the original selection order.
    slots = jnp.arange(keys.shape[-1], dtype=jnp.int32)
    key, other = keys[..., :, None], keys[..., None, :]
    earlier = (other < key) | ((other == key) & (slots[None, :] < slots[:, None]))
    rank = earlier.sum(-1, dtype=jnp.int32)
    return (rank[..., :, None] == slots).argmax(-2).astype(jnp.int32)


@dataclass(frozen=True, eq=False)
class FixedTeams:
    """Build indices in seat and slot order, including the lead at slot zero."""

    options: jax.Array
    draft = False

    def __post_init__(self):
        rows = self.options
        if (
            not isinstance(rows, jax.Array)
            or rows.ndim != 2
            or rows.shape[0] != 2
            or not 1 <= rows.shape[1] <= 6
            or rows.dtype != jnp.int32
            or rows.devices() != {cuda_device()}
        ):
            raise ValueError("Expected two equally sized rows of CUDA int32 build indices")

    @property
    def size(self):
        return self.options.shape[1]

    def sample(self, seed):
        return self.options


@jax.jit
def _checks(size, weight, group, cap, excludes, probabilities, account, tier, lead, wild):
    """Reduce the constraints once, before any samples are drawn."""
    allowed = weight > 0
    # Capped pools are disjoint. Count the excess once per pool and subtract
    # one slot per exclusive pair to bound the length of every greedy draw.
    members = group.astype(bool)
    first = jnp.diag(members) & ~jnp.tril(members, -1).any(-1)
    counts = (allowed[:, None, :] & members).sum(-1)
    excess = jnp.maximum(counts - cap, 0) * first
    pairs = jnp.triu(excludes, 1) & allowed[:, :, None] & allowed[:, None, :]
    lower = allowed.sum(-1) - excess.sum(-1) - pairs.sum((-2, -1))
    reachable = (
        (account[:, :, None, None] > 0) & (tier[:, None, :, None] > 0) & allowed[None, :, None, :]
    )
    valid = [(jnp.isfinite(x) & (x >= 0)).all() for x in (account, tier, weight, probabilities)]
    return jnp.stack(
        (
            jnp.stack(valid).all(),
            jnp.diag(excludes).all() & (excludes == excludes.T).all(),
            ((lead >= -1) & (lead < weight.shape[-1])).all(),
            ((account.sum(-1) > 0) & (tier.sum(-1) > 0)).all(),
            ((account == 0) | (lead[:, None] < 0) | allowed[:, lead].T).all(),
            ((account == 0) | jnp.where(wild, allowed.any(-1), lower >= size)).all(),
            (~reachable | jnp.isclose(probabilities.sum(-1), 100)).all(),
        )
    )


@dataclass(frozen=True, eq=False)
class Warehouse:
    """One policy action per individual build. Only the team suit is deferred."""

    builds: jax.Array  # [seat, candidate, suit] build IDs, -1 when unavailable
    species: jax.Array  # [seat, candidate] index into TeamPool.group/cap, -1 for padding
    tier: jax.Array  # [seat, candidate] index into the configured tiers
    suits: jax.Array  # [seat, suit] eligible account-wide equipment

    @property
    def action_count(self):
        # Reserve a distinct final action for STOP even with very small boxes.
        return max(OPEN_COUNT, *self.builds.shape[1:]) + 1


@dataclass(frozen=True, eq=False)
class TeamPool:
    size: int  # battle slots per side, independent of the size of the BP squad
    weight: jax.Array  # [account class, species]
    group: jax.Array  # [species, species], same capped pool
    cap: jax.Array
    excludes: jax.Array  # identity and mutually exclusive forms
    options: jax.Array  # [account class, tier, species, variant]
    probabilities: jax.Array
    account: jax.Array  # seat-specific weights, including any fixed choices
    tier: jax.Array
    lead: jax.Array
    box: Warehouse | None = None
    wild: bool = False

    @property
    def draft(self):
        return self.box is not None

    def __post_init__(self):
        if not 1 <= self.size <= 6:
            raise ValueError("Expected a team of one to six fighters")
        if (self.draft and self.size != bp.TEAM) or (self.wild and not self.draft):
            raise ValueError("OpenSeer BP requires a 6v6 scenario")
        device = cuda_device()
        suits, tiers, species, variants = self.options.shape
        tables = (
            (self.weight, (suits, species), jnp.float32),
            (self.group, (species, species), jnp.int32),
            (self.cap, (species,), jnp.int32),
            (self.excludes, (species, species), jnp.bool_),
            (self.options, (suits, tiers, species, variants), jnp.int32),
            (self.probabilities, self.options.shape, jnp.float32),
            (self.account, (2, suits), jnp.float32),
            (self.tier, (2, tiers), jnp.float32),
            (self.lead, (2,), jnp.int32),
        )
        if self.draft:
            _, k, slots = self.box.builds.shape
            tables += (
                (self.box.builds, (2, k, slots), jnp.int32),
                (self.box.species, (2, k), jnp.int32),
                (self.box.tier, (2, k), jnp.int32),
                (self.box.suits, (2, slots), jnp.bool_),
            )
        for array, shape, dtype in tables:
            if (
                not isinstance(array, jax.Array)
                or array.devices() != {device}
                or array.shape != shape
                or array.dtype != dtype
                or not array.size
            ):
                raise ValueError(f"Expected a CUDA table with shape {shape} and dtype {dtype}")
        checks = _checks(
            bp.MIN_SIZE if self.draft else self.size,
            self.weight,
            self.group,
            self.cap,
            self.excludes,
            self.probabilities,
            self.account,
            self.tier,
            self.lead,
            self.wild,
        )
        errors = (
            "Invalid sampling weights",
            "Expected symmetric exclusions including self",
            "Invalid lead index",
            "empty account distribution",
            "unavailable lead",
            "insufficient eligible pets for the requested team size",
            "missing build distribution",
        )
        for valid, message in zip(jax.device_get(checks), errors, strict=True):
            if not valid:
                raise ValueError(message)

    def sample(self, seed):
        """Draw native lineups. OpenSeer squads are composed by policy actions."""
        if self.draft:
            raise ValueError("OpenSeer requires policy selection from the warehouse")
        # Sampling is independent of both action draws and battle RNG.
        n = self.size
        u = jax.random.uniform(jax.random.fold_in(jax.random.key(seed), 0x7465616D), (2, 2 + 3 * n))

        def choose(weights, roll):
            cdf = jnp.cumsum(weights, axis=-1)
            return (cdf > roll[..., None] * cdf[..., -1:]).argmax(axis=-1)

        suit = choose(self.account, u[:, 0])
        tier = choose(self.tier, u[:, 1])
        weights = self.weight[suit]
        forced = self.lead

        def pick(carry, i):
            w, counts = carry
            choice = choose(w, u[:, 2 + i])
            choice = jnp.where((i == 0) & (forced >= 0), forced, choice)
            counts = counts + self.group[choice]
            illegal = self.excludes[choice] | (counts >= self.cap)
            return (jnp.where(illegal, 0, w), counts), choice

        _, chosen = jax.lax.scan(
            pick, (weights, jnp.zeros_like(weights, dtype=jnp.int32)), jnp.arange(n)
        )
        # Shuffle to hide the draw order. A fixed lead stays in slot zero.
        order = u[:, -n:]
        order = order.at[:, 0].set(jnp.where(forced >= 0, -1.0, order[:, 0]))
        ids = jnp.take_along_axis(chosen.T, _rank_order(order), axis=-1)
        keys = (suit[:, None], tier[:, None], ids)
        variant = choose(self.probabilities[keys], u[:, 2 + n : -n])
        return self.options[*keys, variant]
