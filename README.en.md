# SeerJAX

> [!WARNING]
> **Disclaimer and project scope**
>
> SeerJAX is an unofficial, noncommercial simulator for offline research on battle mechanics and high-performance computing. It is independent of the game's publisher and operators.
>
> **We do not support using deep learning, reinforcement learning or automated decision-making to participate in public online PvP matches.** Please respect fair play and other players.
>
> This release provides the offline engine and its interfaces. It excludes agent training code, model implementations, pretrained weights, policy evaluation tools, and interfaces for connecting to or testing against live matches. The included tests check offline engine behavior.

[简体中文](README.md) · [Battle API](docs/api.md#english-quick-guide) · [6v6 data](docs/data.md#english-quick-guide)

SeerJAX simulates Seer battles in parallel with JAX on NVIDIA GPUs. Each battle has an independent seed, phase and terminal state. All battles in a batch share compiled rule tables.

## Run a 2v2 battle

Use Linux x86-64 or WSL2, Python 3.12, uv and an NVIDIA driver supporting CUDA 13. Run these commands from the repository root. Set `UV_PROJECT_ENVIRONMENT` in advance to reuse an existing external project environment.

```bash
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/workspace/envs/venv/seer-jax}"
uv sync --locked --inexact --python 3.12
source "$UV_PROJECT_ENVIRONMENT/bin/activate"
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
python -m examples.battle
python -m examples.batched_env
```

Both examples use the bundled teams and require no account or additional data. The first submits one legal action per side and prints the round, rewards and terminal flag. The second advances eight games in parallel with six turns of public history. JAX compiles CUDA code on the first run.

## Scenarios and interfaces

| Scenario | Entry point | Inputs |
| --- | --- | --- |
| Fixed teams, 2v2 | `rules.CALIBRATED` | Bundled |
| Preset teams, 6v6 | `rules.PVP_6V6` | Pinned native snapshots |
| Team selection and draft, 6v6 | `rules.PVP_6V6` with `engine=rules.OPENSEER` | Full external catalog and rule graph |

See the [data guide](docs/data.md) for setup and validation. The [single-game API](seerjax/battle.py) exposes seat observations, legal actions, transitions and restarts. The [batch API](seerjax/env.py) automatically restarts finished games while retaining their terminal transitions. [Extension protocols](seerjax/interfaces.py) specify types for external components. The [custom rule pack test](tests/test_engine.py) shows how to create a small scenario.

Run `python -m pytest -q` on CUDA. Tests requiring optional snapshots are skipped when those inputs are absent. The engine requires an NVIDIA GPU.

## Optional GPU implementations

[CUDA C++ and Triton sources](extras/README.md) cover fixed 1v1 battles and a subset of 6v6 rule graphs. A JAX FFI binding is included for 1v1. For full-catalog play, use `rules.OPENSEER` with the [JAX CUDA port](seerjax/full/).

## Acknowledgments

Thanks to the authors and contributors of [OpenSeer](https://github.com/hmty-CHEN/OpenSeer). The `rules.OPENSEER` engine ports battle rules, the catalog, equipment and observations from [OpenSeer 1.3.16 (9417bbca)](https://github.com/hmty-CHEN/OpenSeer/tree/9417bbcae01e0ecd09f126341796a0c12c3705bf) to JAX CUDA.

Thanks also to [PokeJAX](https://arxiv.org/abs/2603.12145) and the contributors to [Seer Fight Lab](https://github.com/delightedMaster/seer-fight-lab/tree/8b8b9b43446cecbf4f7f30568ac2ca657e1c08c3), [DeepSee-R](https://github.com/twangrbag/DeepSee-R/tree/506749fd23a7d5f425b01c82121bbfb3a06aa192/sim) and [AstraSeer](https://github.com/Yozakur4/AstraSeer/tree/7a6ce6b18c7f33d6cb22cbc375ffe224321ca97e).

## License and sources

Original work is distributed under [PolyForm Noncommercial 1.0.0](LICENSE). See the [OpenSeer notice](tools/openseer/NOTICE) and [Apache 2.0 license](tools/openseer/LICENSE.OpenSeer) for port details. Thanks to [SeerAPI](https://github.com/SeerAPI) for public rule data. External data and game content remain subject to their respective terms.
