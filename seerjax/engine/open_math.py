"""CUDA arithmetic for OpenSeer 9417bbca, engine/src/core.cpp.

The scheduler owns draw consumption and status hooks. These functions take the
resolved values so a vmapped lane needs no host-side random choices.
"""

import jax
import jax.numpy as jnp

from ..hardware import cuda_device
from .context import staged


def initiative(skill, priority, speed, force_first, challenger, tie):
    """Return (acting seat, consumes tie draw) for one simultaneous choice."""
    cuda_device()
    # core.cpp:780–794. A lower nonzero forced-first tier wins. Identical
    # forced tiers favor the host regardless of priority and speed.
    tier = jnp.where(force_first > 0, force_first, 99)
    priority = jnp.clip(priority, -128, 127)
    both = skill.all()
    forced = (tier < 99).any()
    same_priority = priority[0] == priority[1]
    same_speed = speed[0] == speed[1]
    random_tie = both & ~forced & same_priority & same_speed
    normal = jnp.where(
        same_priority,
        jnp.where(same_speed, tie, speed[1] > speed[0]),
        priority[1] > priority[0],
    )
    mandatory = jnp.where(tier[0] == tier[1], 1 - challenger, tier[1] < tier[0])
    passive = jnp.where(skill.any(), skill[1], challenger)
    first = jnp.where(both, jnp.where(forced, mandatory, normal), passive)
    return first.astype(jnp.int32), random_tie


def accuracy(base, stage):
    """Accuracy in percentage points before equipment and status modifiers."""
    cuda_device()
    # Accuracy's negative levels use their own progression (core.cpp:680).
    rate = jnp.array([0.25, 0.35, 0.45, 0.55, 0.7, 0.85, 1, 1.5, 2, 2.5, 3, 3.5, 4], jnp.float32)
    return base * rate[jnp.clip(stage, -6, 6) + 6]


def hit(aim, sure, evade, draw):
    """Resolve the accuracy gate with an integer draw in [0, 10000)."""
    cuda_device()
    threshold = (aim * 100).astype(jnp.int32)
    return sure | (~evade & ((aim >= 100) | (draw < threshold)))


def critical_stages(stages, crit, is_phys):
    """Clear a positive matching defensive stage on the receiving seat only."""
    cuda_device()
    column = jnp.where(is_phys, 1, 3)
    reset = crit[:, None] & (jnp.arange(6) == column[:, None])
    return jnp.where(reset[::-1] & (stages > 0), 0, stages)


def cut(damage, pct):
    """Round the *removed* amount down for a separate reduction event."""
    cuda_device()
    pct = jnp.clip(pct, 0, 100)
    # Split before multiplying so large multi-hit totals stay within int32.
    return damage - ((damage // 100) * pct + (damage % 100) * pct // 100)


def damage(
    power,
    attack,
    defense,
    atk_stage,
    def_stage,
    defense_pct,
    multiplier,
    roll,
    crit,
    resistance,
    count,
    *,
    allow_zero=False,
):
    """Initial attack damage after random spread and hits (core.cpp:595–604).

    Pass the remaining defense percentage, STAB times effectiveness, and
    roll in [217, 255]. Only effect 2581 keeps the base term at zero power.
    """
    cuda_device()
    attack = jnp.maximum(1, staged(attack, atk_stage))
    effective = jnp.where(crit, jnp.minimum(0, def_stage), def_stage)
    defense = jnp.maximum(1, staged(defense, effective))
    defense = jnp.maximum(1, defense * jnp.clip(defense_pct, 0, 100) // 100)
    # The single precision-sensitive quotient uses the engine's double
    # precision. Truncation precedes the random roll and critical resistance.
    with jax.enable_x64():
        base = 42.0 * jnp.asarray(power, jnp.float64) * attack / defense / 50.0 + 2.0
        typed = (base * multiplier).astype(jnp.int32)
    rolled = typed * roll // 255
    critical = (rolled * (100 - jnp.clip(resistance, 0, 100)) // 100) * 2
    amount = jnp.where(crit, critical, rolled) * jnp.maximum(1, count)
    return jnp.where((power > 0) | ((power == 0) & allow_zero), amount, 0)
