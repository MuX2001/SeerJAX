"""The six-on-six PvP preset, including both ranked and unlimited team selection."""

from .library import Library, Match
from .scenario import compile_scenario, load

__all__ = ["Library", "Match", "compile_scenario", "load"]
