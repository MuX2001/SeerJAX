"""Standalone GPU kernels for a fixed two-move 1v1 battle."""

# First turn, HP and PP, stages and effects, RNG words, masks and match counters.
OPENING = (1, 571, 537, 5, 40, 35, 40) + (0,) * 12 + (2051, 2051, 0, 0)
