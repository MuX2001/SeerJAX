"""Indexed battle rules for JAX Mosaic GPU. Tables are shared by every match."""

import hashlib
import json
import math
from dataclasses import dataclass
from functools import cache

import jax
import jax.numpy as jnp
import numpy as np

from ..hardware import cuda_device
from ..rules import OPENSEER_REVISION
from .catalog import ROOT


@dataclass(frozen=True)
class Options:
    """Static OpenSeer battle options for fixed teams and custom warehouses."""

    allow_pass: bool = False
    det: bool = False
    crit_res_def: bool = True
    status_turns: tuple[int, int] = (2, 3)
    retreat: int = 0
    w_win: float = 1.0
    w_hp: float = 0.0
    w_ko: float = 0.0

    def __post_init__(self):
        if any(type(x) is not bool for x in (self.allow_pass, self.det, self.crit_res_def)):
            raise TypeError("Expected boolean combat switches")
        if type(self.retreat) is not int or not 0 <= self.retreat <= 255:
            raise ValueError("Retreat threshold must be a turn number or zero to disable")
        lo, hi = self.status_turns
        if type(lo) is not int or type(hi) is not int or not 1 <= lo <= hi <= 127:
            raise ValueError("Expected an ordered pair of positive signed byte status durations")
        if not all(math.isfinite(w) for w in (self.w_win, self.w_hp, self.w_ko)):
            raise ValueError("Nonfinite reward weight")

    def packed(self):
        lo, hi = self.status_turns
        return (self.allow_pass | self.det << 8 | self.crit_res_def << 24, lo | hi << 16)


DEFAULT_OPTIONS = Options()
_DEFAULT_PACKED = DEFAULT_OPTIONS.packed()


@jax.tree_util.register_static
class Program:
    def __init__(self, path, config):
        self.meta = m = json.loads((path / "graph.json").read_bytes())
        if m["revision"] != OPENSEER_REVISION or m["format"] != 2:
            raise ValueError("Wrong OpenSeer rule graph version")
        self.words = m["size_env"] // 4

        def table(name):
            data = (path / f"{name}.u32").read_bytes()
            if hashlib.sha256(data).hexdigest() != m[name]["sha256"]:
                raise ValueError(f"Rule table changed: {name}")
            raw = np.frombuffer(data, dtype="<u4").reshape(m[name]["shape"])
            array = jax.device_put(raw, cuda_device())
            if name == "nodes" and config != _DEFAULT_PACKED:
                # Specialize only the Cfg literal identified and validated at
                # lowering time. Opening hooks already see the requested rules.
                return array.at[m["config_literal"], 1:3].set(jnp.asarray(config, jnp.uint32))
            return array

        self.tables = tuple(table(k) for k in ("nodes", "branches", "targets", "constants"))

    @cache  # noqa: B019 - one immutable program per process
    def _kernel(self, batch):
        from .kernel import compile_rules

        return compile_rules(self.meta, batch)

    def run(self, memory, commands):
        """Execute per-lane decisions. Input columns are command and up to ten args.

        Return a new state and acceptance flag. Negative values indicate a graph
        fault. The original state is preserved for any unsuccessful submission.
        """
        cuda_device()
        batch = memory.shape[0]
        if memory.shape != (batch, self.words) or commands.shape != (batch, 11):
            raise ValueError("Invalid OpenSeer GPU buffers")
        out, flags, _ = self._kernel(batch)(*self.tables, memory, commands.astype(jnp.int32))
        return jnp.where((flags > 0)[:, None], out, memory), flags

    @cache  # noqa: B019 - one immutable program per process
    def lane(self):
        # Teach JAX how to batch this primitive. Even nested vmaps
        # fold into one launch, and each lane can have a different command.
        from jax.custom_batching import custom_vmap

        @custom_vmap
        def invoke(memory, args):
            mem, status = self.run(memory.reshape(-1, self.words), args.reshape(-1, 11))
            return mem.reshape(memory.shape), status.reshape(memory.shape[:-1])

        @invoke.def_vmap
        def batch(size, batched, memory, args):
            if not batched[0]:
                memory = jnp.broadcast_to(memory, (size, *memory.shape))
            if not batched[1]:
                args = jnp.broadcast_to(args, (size, *args.shape))
            # Outer maps still have to pass through the same batching rule.
            return invoke(memory, args), (True, True)

        return invoke


@cache
def load(config=_DEFAULT_PACKED):
    with jax.ensure_compile_time_eval():
        return Program(ROOT, config)
