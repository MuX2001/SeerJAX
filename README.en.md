<h1 align="center">SeerJAX</h1>

> [!WARNING]
> **Disclaimer** SeerJAX is an unofficial, noncommercial offline research project independent of the game's publisher and operators. **We do not support using deep learning, reinforcement learning or automated decisions in public online PvP.**
>
> This release includes the offline engine and extension interfaces. It excludes training code, model implementations, weights, policy evaluation tools and interfaces for connecting to or testing against live matches.

<p align="center">
  <a href="README.md">简体中文</a> · <strong>English</strong> &nbsp;|&nbsp;
  <a href="#quick-start">Quick start</a> ·
  <a href="#training-speed">Training speed</a> ·
  <a href="#policy-rankings">Policy rankings</a> ·
  <a href="docs/data.md#english-quick-guide">Data</a> ·
  <a href="docs/api.md#english-quick-guide">API</a>
</p>

[![SeerJAX architecture showing battle data, rule modeling and parallel self-play on the GPU](architecture.png)](architecture.png)

<p align="center">
  <a href="docs/stack.html">Interactive diagram (open locally, Chinese)</a> ·
  <a href="seerjax/battle.py">Single battle</a> ·
  <a href="seerjax/env.py">Batched environment</a> ·
  <a href="seerjax/interfaces.py">Extension interfaces</a>
</p>

SeerJAX is a JAX battle engine for self-play in Seer. It runs team selection, drafting, turn resolution and resets in parallel on NVIDIA GPUs. Scenarios range from fixed 2v2 teams to 6v6 battles with the full catalog.

[SeerTrace](https://github.com/MuX2001/SeerTrace) collects replays and exports turn-by-turn data as CSV and JSONL.

## Training speed

JAX PPO · RTX 5060 Ti · i5-12600KF · Joint steps/s including updates · [Methods](benchmarks/README.md#english)

### 6v6 · Full catalog

OpenSeer led at the three smaller batch sizes. At 8,192 battles, SeerJAX reached **280,783 steps/s**, **1.30×** OpenSeer’s rate on 16 threads.

![SeerJAX and OpenSeer training speeds at four batch sizes](benchmarks/figures/throughput.svg)

### 6v6 · 27-species subset

| Parallel battles | SeerJAX | SeerCUDA | SeerTriton |
| ---: | ---: | ---: | ---: |
| 128 | 44,214 | **51,750** | 2,941 |
| 1,024 | 254,604 | **284,976** | 19,673 |
| 4,096 | **547,316** | 448,838 | 71,848 |
| 8,192 | **599,093** | 362,181 | 128,335 |

### 1v1 · Fixed opponent

512 parallel duels · 6 seeds · 4,096 evaluation games per seed, alternating sides

| Engine | Training steps/s | Initial score | Final score |
| --- | ---: | ---: | ---: |
| SeerJAX | 9,899,623 | 60.91% | 81.88% |
| SeerCUDA | 9,879,810 | 60.91% | 81.89% |
| SeerTriton | 10,296,636 | 60.91% | 81.88% |

[Full catalog CSV](benchmarks/training.csv) · [6v6 subset CSV](benchmarks/six.csv) · [1v1 CSV](benchmarks/duel.csv) · [Port validation](benchmarks/fidelity.md#english)

<details>
<summary>Historical results · Small-scale 6v6 · seerjax-v1, OpenSeer, Fight Lab</summary>

| Baseline · Model | Species | Battles | seerjax-v1 steps/s | Baseline steps/s | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| OpenSeer · MLP | 24 | 128 | 109,661 | 40,352 | 2.72× |
| OpenSeer · MLP | 24 | 4,096 | 1,121,701 | 301,538 | 3.72× |
| Fight Lab · MLP | 16 | 128 | 160,505 | 3,935 | 40.79× |
| Fight Lab · Transformer | 21 | 128 | 5,399 | 2,002 | 2.70× |

Rules and observations varied by engine. [Full report](benchmarks/historical.md#english-summary)

</details>

## Policy rankings

**Belief-PPO + GNN** scored **90.36%**, topping a 45-policy 6v6 round robin across 126,720 games.

![Final 6v6 policy scores for nine algorithms and five models](benchmarks/figures/rankings.svg)

Each policy played 5,632 games. Training budgets varied. [Standings and steps](benchmarks/rankings.csv) · [Format](benchmarks/README.md#english)

## Quick start

Use Linux or WSL2, Python 3.12, uv and a driver supporting CUDA 13. The bundled 2v2 teams require no account or external data.

```bash
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/workspace/envs/venv/seer-jax}"
uv sync --locked --inexact --python 3.12
source "$UV_PROJECT_ENVIRONMENT/bin/activate"
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
python -m examples.battle
python -m examples.batched_env
```

The first example advances one step. The second runs eight battles in parallel. Run `python -m pytest -q` to check the engine.

## Battle modes

| Scenario | Entry point | Inputs |
| --- | --- | --- |
| Fixed teams, 2v2 | `rules.CALIBRATED` | Bundled |
| Preset teams, 6v6 | `rules.PVP_6V6` | Pinned native snapshots |
| Team selection and draft, 6v6 | `rules.PVP_6V6` with `engine=rules.OPENSEER` | Full external catalog and rule graph |

Full 6v6 supports [bans, private leads and reserves](seerjax/engine/bp.py). See the [rule pack example](tests/test_engine.py) for custom scenarios. Separate [CUDA C++ and Triton implementations](extras/README.md) cover a fixed duel and a subset of 6v6 rules.

## Acknowledgments

Thanks to the authors and contributors of [OpenSeer](https://github.com/hmty-CHEN/OpenSeer). The `rules.OPENSEER` engine ports battle rules, the catalog, equipment and observations from [OpenSeer 1.3.16 (9417bbca)](https://github.com/hmty-CHEN/OpenSeer/tree/9417bbcae01e0ecd09f126341796a0c12c3705bf) to JAX CUDA.

[PokeJAX](https://arxiv.org/abs/2603.12145) inspired the self-play approach. Thanks to the authors and contributors of [Seer Fight Lab](https://github.com/delightedMaster/seer-fight-lab/tree/8b8b9b43446cecbf4f7f30568ac2ca657e1c08c3), [DeepSee-R](https://github.com/twangrbag/DeepSee-R/tree/506749fd23a7d5f425b01c82121bbfb3a06aa192/sim) and [AstraSeer](https://github.com/Yozakur4/AstraSeer/tree/7a6ce6b18c7f33d6cb22cbc375ffe224321ca97e).

## License and sources

Original work is distributed under [PolyForm Noncommercial 1.0.0](LICENSE). See the [OpenSeer notice](tools/openseer/NOTICE) and [Apache 2.0 license](tools/openseer/LICENSE.OpenSeer) for port details. Thanks to [SeerAPI](https://github.com/SeerAPI) for public rule data. External data and game content remain subject to their respective terms.
