"""Structural types for external JAX components. All state is explicit."""

from typing import Protocol

from jax import Array


class Model[Params, Observation, Memory, Output](Protocol):
    """Infer dimensions from an example seat observation, including its mask."""

    def init(self, key: Array, example: Observation) -> Params: ...

    def apply(
        self, params: Params, observation: Observation, memory: Memory, key: Array
    ) -> tuple[Output, Memory]: ...


class Policy[Params, Observation, Memory, Info](Protocol):
    """Return action indices, updated memory and optional per-decision information."""

    def act(
        self, params: Params, observation: Observation, memory: Memory, key: Array
    ) -> tuple[Array, Memory, Info]: ...


class Algorithm[State, Trajectory, Metrics](Protocol):
    """The caller defines the trajectory schema, state and metrics as PyTrees."""

    def update(self, state: State, trajectory: Trajectory, key: Array) -> tuple[State, Metrics]: ...
