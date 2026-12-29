"""The public battle contract. Arrays in one lane have side as their leading axis."""

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from . import bp
from .program import Scenario


class View(NamedTuple):
    features: Array
    mask: Array
    need: Array


class Transition(NamedTuple):
    state: "State"
    rewards: Array
    invalid: Array


class State(NamedTuple):
    scenario: Scenario
    rng: Array
    round: Array
    challenger: Array
    team: Array  # build indices [2,K], -1 for unfilled BP slots
    stats: Array  # equipped HP/Atk/Def/SpAtk/SpDef/Spd [2,K,6]
    hp: Array
    pp: Array
    active: Array
    seen: Array
    pending: Array
    done: Array
    outcome: Array
    stages: Array  # active stat stages [2,6]
    effects: Array  # on-field and team counters [2,E]
    status: Array  # status turns [2,status]
    memory: Array  # per-fighter counters [2,K,E]
    vanished: Array  # team effects exclude departed fighters
    last: Array  # resolved move, priority and received attack damage
    potions: Array | None  # OpenSeer per-seat inventory, doses and public use information
    draft: bp.Draft | None
    raw: Array | None  # packed rule state, shared by the full battle and observation kernels

    @property
    def drafting(self):
        return (
            self.draft.stage != bp.BATTLE if self.draft is not None else jnp.zeros_like(self.done)
        )

    @property
    def present(self):
        return self.team >= 0

    def effect(self, key):
        return self.effects[..., self.scenario.book.slots[key]]

    @property
    def rows(self):
        if self.scenario.full:
            from ..full.battle import rows

            return rows(self)
        return self.scenario.build(self.team)

    @property
    def ids(self):
        return self.rows[..., 0]


def active_rows(rows, active):
    return rows[jnp.arange(2), active]


def replace_active(rows, active, values):
    return rows.at[jnp.arange(2), active].set(values)
