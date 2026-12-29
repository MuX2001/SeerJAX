"""Advance the built-in 2v2 scenario by one joint action on CUDA."""

import jax

from seerjax import battle, rules


def main():
    game = battle.load_scenario(rules.CALIBRATED)
    state = battle.reset(42, size=game.size, rules=game)
    view = battle.observe(state)
    # Pick the first legal slot independently for each seat.
    actions = view.mask.argmax(axis=-1)
    tr = jax.jit(battle.step)(state, actions)
    print("actions", actions, "round", tr.state.round)
    print("rewards", tr.rewards, "done", tr.state.done, "invalid", tr.invalid)


if __name__ == "__main__":
    main()
