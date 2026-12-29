"""Advance eight independent 2v2 battles with public turn histories on CUDA."""

import jax

from seerjax import battle, env, rules


def main():
    game = battle.load_scenario(rules.CALIBRATED)
    arena = env.reset(game, seed=42, batch=8, history=True)
    view = jax.jit(env.observe)(arena)
    actions = view.mask.argmax(axis=-1)
    next_arena, tr = jax.jit(env.step)(arena, actions)
    print("action shape", actions.shape, "history shape", view.history.shape)
    # The original transition keeps the result even when a lane restarts.
    print("done", tr.state.done, "invalid", tr.invalid)
    print("next rounds", next_arena.state.round)


if __name__ == "__main__":
    main()
