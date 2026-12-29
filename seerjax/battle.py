"""Compile a matchup once, then run every team size through the same JAX transition."""

import jax
import jax.numpy as jnp

from . import rules as ruleset
from .engine import actions, bp
from .engine.actions import HEAL, RESTORE, SWITCH
from .engine.battle import legal_mask, observe, start, step
from .engine.program import Scenario
from .engine.state import State, Transition, View

__all__ = [
    "HEAL",
    "RESTORE",
    "SWITCH",
    "State",
    "Transition",
    "View",
    "actions",
    "bp",
    "legal_mask",
    "load_scenario",
    "observe",
    "reset",
    "restart",
    "step",
]


def load_scenario(rules, match=None, *, engine=None) -> Scenario:
    """Resolve a battle preset or accept an already compiled scenario."""
    if isinstance(rules, Scenario):
        if engine is not None and engine != rules.engine:
            raise ValueError("A compiled scenario fixes its engine")
        if match is not None:
            raise ValueError("A compiled scenario fixes the matchup")
        return rules
    if rules == ruleset.PVP_6V6:
        from .pvp_6v6 import load
    elif rules == ruleset.CALIBRATED:
        from .pvp_2v2 import load
    else:
        raise ValueError("unknown rules")
    # Presets own static tables even when reset is first invoked inside jit.
    with jax.ensure_compile_time_eval():
        return load(match, engine=ruleset.NATIVE if engine is None else engine)


def reset(seed, size=6, *, rules=ruleset.PVP_6V6, match=None, engine=None) -> State:
    if type(size) is not int or not 1 <= size <= 6:
        raise ValueError("expected team size 1 through 6")
    if isinstance(seed, int) and not 0 <= seed < 2**32:
        raise ValueError("seed outside uint32")
    if not isinstance(seed, int) and (seed.shape != () or seed.dtype != jnp.uint32):
        raise ValueError("expected a scalar uint32 seed")
    scenario = load_scenario(rules, match, engine=engine)
    if size != scenario.size:
        raise ValueError(f"Scenario requires size={scenario.size}")
    return start(jnp.asarray(seed, jnp.uint32), scenario)


def restart(s: State, seed) -> State:
    """Resample on device using the original tables."""
    return start(jnp.asarray(seed, jnp.uint32), s.scenario)
