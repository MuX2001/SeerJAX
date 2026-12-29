<h1 align="center">SeerJAX</h1>

> [!WARNING]
> **Disclaimer and project scope**
>
> SeerJAX is an unofficial, noncommercial simulator for offline research on battle mechanics and high-performance computing. It is independent of the game's publisher and operators.
>
> **We do not support using deep learning, reinforcement learning or automated decision-making to participate in public online PvP matches.** Please respect fair play and other players.
>
> This release provides the offline engine and its interfaces. It excludes agent training code, model implementations, pretrained weights, policy evaluation tools, and interfaces for connecting to or testing against live matches. The included tests check offline engine behavior.

<p align="center">
  <strong>A JAX framework for training Seer PvP agents through self-play</strong> · Public offline engine
</p>

<p align="center">
  <a href="README.md">简体中文</a> · <strong>English</strong> &nbsp;|&nbsp;
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/data.md#english-quick-guide">6v6 data</a> ·
  <a href="docs/api.md#english-quick-guide">Battle API</a> ·
  <a href="#performance">Performance</a>
</p>

SeerJAX simulates Seer battles in parallel with JAX on NVIDIA GPUs. Team selection, drafting, turn resolution and automatic resets run on the GPU. Each battle has an independent seed, phase and terminal state. All battles in a batch share compiled rule tables.

[![SeerJAX architecture showing battle data, rule modeling, parallel self-play and PPO training on the GPU](architecture.png)](architecture.png)

*The diagram shows the full research workflow. This release includes the offline engine and extension interfaces. Self-play training and policy updates appear here for context.*

<p align="center">
  <strong>6v6 self-play training · Full OpenSeer rules</strong><br>
  8,192 battles · SeerJAX GPU <strong>280,783 steps/s</strong> · OpenSeer CPU (16 threads) <strong>216,735 steps/s</strong>
</p>

<p align="center">
  <a href="architecture.png">Full size</a> ·
  <a href="docs/stack.html">Interactive diagram (open in a local clone, Chinese)</a> ·
  <a href="#performance">Training throughput</a> ·
  <a href="extras/README.md">CUDA C++ and Triton</a>
</p>

Both environments used the same JAX MLP and PPO optimizer on an RTX 5060 Ti. Native OpenSeer led at 128, 1,024 and 4,096 battles. At 8,192 the port delivered **1.30×** the throughput of the faster native configuration at that batch size. Comparing each system’s best measured batch size gives **1.10×**. [Results and measurement details](benchmarks/README.md#english)

## Quick start

Start with the **bundled 2v2 teams**. No account or additional data is required.

Use Linux x86-64 or WSL2, Python 3.12, uv and an NVIDIA driver supporting CUDA 13. Run these commands from the repository root. Set `UV_PROJECT_ENVIRONMENT` in advance to reuse an existing external project environment.

```bash
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/workspace/envs/venv/seer-jax}"
uv sync --locked --inexact --python 3.12
source "$UV_PROJECT_ENVIRONMENT/bin/activate"
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
python -m examples.battle
python -m examples.batched_env
```

The first example submits one legal action per side and prints the round, rewards and terminal flag. The second advances eight games in parallel and keeps the last six turns of public history. JAX compiles CUDA code on the first run.

## Scenarios and interfaces

The OpenSeer 6v6 port uses the [full catalog and equipment tables](docs/data.md#english-quick-guide). Each side chooses 6 to 12 builds from its roster and selects a team outfit. The two sides then [ban opposing picks and privately select a lead and reserves](seerjax/engine/bp.py). Generate the rule tables offline before the first game.

| Scenario | Entry point | Inputs |
| --- | --- | --- |
| Fixed teams, 2v2 | `rules.CALIBRATED` | Bundled |
| Preset teams, 6v6 | `rules.PVP_6V6` | Pinned native snapshots |
| Team selection and draft, 6v6 | `rules.PVP_6V6` with `engine=rules.OPENSEER` | Full external catalog and rule graph |

See the [data guide](docs/data.md) for setup and validation. The [single-game API](seerjax/battle.py) exposes seat observations, legal actions, transitions and restarts. The [batch API](seerjax/env.py) automatically restarts finished games while retaining their terminal transitions. [Extension protocols](seerjax/interfaces.py) specify types for external components. The [custom rule pack test](tests/test_engine.py) shows how to create a small scenario.

Run `python -m pytest -q` on CUDA. Tests requiring optional snapshots are skipped when those inputs are absent. The engine requires an NVIDIA GPU.

## Optional GPU implementations

[CUDA C++ and Triton sources](extras/README.md) cover fixed 1v1 battles and a subset of 6v6 rule graphs. A JAX FFI binding is included for 1v1. For full-catalog play, use `rules.OPENSEER` with the [JAX CUDA port](seerjax/full/).

## Performance

### Full OpenSeer rules · 6v6 training

![End-to-end PPO throughput of the GPU port and native CPU environment at different batch sizes](benchmarks/figures/throughput.svg)

The comparison uses OpenSeer 1.3.16 (`9417bbca`). Both pipelines sample actions during each game, advance battles, restart finished games from a shared pool of prebuilt openings and update the same type of policy. Native OpenSeer uses 8 or 16 CPU threads on an i5-12600KF and transfers data to and from the GPU. The port keeps the training loop on the GPU. Timing excludes drafting, opening generation, compilation and warm-up.

[Training and engine results](benchmarks/README.md#english) · [Per-seed data](benchmarks/training.csv) · [Port validation](benchmarks/fidelity.md#english) · [Specialized 1v1 GPU implementations](benchmarks/scaling.md#english-summary)

### Historical training results · `seerjax-v1`

Before the full port, the original SeerJAX engine delivered **2.72×** and **3.72×** the throughput of the native OpenSeer environment connected to JAX PPO at 128 and 4,096 parallel battles. Those systems differed in rules, observations and reset behavior. The [historical results](benchmarks/historical.md#english-summary) also include standalone simulation and Fight Lab comparisons.

Both Fight Lab comparisons used **128 parallel battles** on December 29, 2026. Within each comparison the two systems shared the pet pool, initial lineups and battle seeds.

| Comparison | SeerJAX (steps/s) | Fight Lab (steps/s) | Throughput ratio |
| --- | ---: | ---: | ---: |
| Same JAX MLP and PPO, 16 species and 102 builds | 160,505 | 3,935 | **40.79×** |
| Equal-sized Transformers, 21 species and 116 builds | 5,399 | 2,002 | **2.70×** |

The first comparison used the same GPU-based JAX policy and PPO updates for both engines. The second compared JAX PPO with Fight Lab’s native PyTorch PPO, each using a BF16 Transformer with 966,018 parameters. In both cases Fight Lab ran battles on the CPU in eight Node.js processes. Timing included communication and device transfers.

The machine ran WSL2 with one RTX 5060 Ti and an i5-12600KF. Each iteration sampled 128 battles × 64 steps and ran two PPO epochs. Each window covered four iterations and ended with a GPU synchronization. After compilation and three warm-up windows, 31 consecutive timed windows yielded **1,015,808 steps**.

One step advances one battle for both players. Throughput is total steps divided by elapsed time, including team selection, resets, action sampling, simulation, advantage estimation and parameter updates. Rules, observations and battle trajectories differed between systems. These figures measure the training systems as a whole. They cannot establish standalone engine speed, OpenSeer port performance or policy strength. Reproducing them requires training code outside this release.

[Report an issue](https://github.com/MuX2001/SeerJAX/issues)

## Acknowledgments

Thanks to the authors and contributors of [OpenSeer](https://github.com/hmty-CHEN/OpenSeer). The `rules.OPENSEER` engine ports battle rules, the catalog, equipment and observations from [OpenSeer 1.3.16 (9417bbca)](https://github.com/hmty-CHEN/OpenSeer/tree/9417bbcae01e0ecd09f126341796a0c12c3705bf) to JAX CUDA.

[PokeJAX](https://arxiv.org/abs/2603.12145) inspired the self-play approach. Thanks to the authors and contributors of [Seer Fight Lab](https://github.com/delightedMaster/seer-fight-lab/tree/8b8b9b43446cecbf4f7f30568ac2ca657e1c08c3), [DeepSee-R](https://github.com/twangrbag/DeepSee-R/tree/506749fd23a7d5f425b01c82121bbfb3a06aa192/sim) and [AstraSeer](https://github.com/Yozakur4/AstraSeer/tree/7a6ce6b18c7f33d6cb22cbc375ffe224321ca97e).

## License and sources

Original work is distributed under [PolyForm Noncommercial 1.0.0](LICENSE). See the [OpenSeer notice](tools/openseer/NOTICE) and [Apache 2.0 license](tools/openseer/LICENSE.OpenSeer) for port details. Thanks to [SeerAPI](https://github.com/SeerAPI) for public rule data. External data and game content remain subject to their respective terms.
