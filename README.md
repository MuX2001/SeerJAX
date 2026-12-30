<h1 align="center">SeerJAX</h1>

> [!WARNING]
> **免责声明**　SeerJAX 是非官方、非商业的离线研究项目，与游戏官方及运营方无关联。**我们不支持使用深度学习、强化学习或其他自动化决策参与公开线上 PvP。**
>
> 公开版仅提供离线引擎和扩展接口，不提供训练代码、模型实现、权重、策略评测工具或线上对战接入与测试接口。

<p align="center">
  <strong>简体中文</strong> · <a href="README.en.md">English</a> &nbsp;|&nbsp;
  <a href="#快速开始">快速开始</a> ·
  <a href="#训练速度">训练速度</a> ·
  <a href="#策略排名">策略排名</a> ·
  <a href="docs/data.md">数据准备</a> ·
  <a href="docs/api.md">API</a>
</p>

[![SeerJAX 架构图，展示对战数据、规则建模和 GPU 并行自博弈](architecture.png)](architecture.png)

<p align="center">
  <a href="docs/stack.html">交互架构图（本地打开）</a> ·
  <a href="seerjax/battle.py">单局接口</a> ·
  <a href="seerjax/env.py">批量环境</a> ·
  <a href="seerjax/interfaces.py">策略与算法接口</a>
</p>

SeerJAX 是基于 JAX 的《赛尔号》自博弈对战引擎。它在 NVIDIA GPU 上并行完成组队、禁选、回合结算和自动重开，支持固定阵容 2v2 和完整图鉴 6v6。

[SeerTrace](https://github.com/MuX2001/SeerTrace) 可从本地缓存采集对战回放，将每回合的出招、换宠和伤害导出为 CSV 和 JSONL。

## 训练速度

### 6v6 · 完整图鉴

同一套 JAX PPO，8,192 局并行时，SeerJAX 达到 **280,783 步/秒**，是 OpenSeer 16 线程的 **1.30 倍**。

![6v6 PPO 训练吞吐，128 至 4,096 局时 OpenSeer 领先，8,192 局时 SeerJAX 领先](benchmarks/figures/throughput.svg)

RTX 5060 Ti · i5-12600KF · [计时方法与数据](benchmarks/README.md) · [移植一致性](benchmarks/fidelity.md)

### 6v6 · 三种 GPU 后端

三个后端用同一套 JAX PPO，在 27 种精灵、134 套配装和 142 个技能的规则子集上训练。下表为每秒联合步数，含策略更新。

| 并行局数 | SeerJAX | SeerCUDA | SeerTriton |
| ---: | ---: | ---: | ---: |
| 128 | 44,214 | **51,750** | 2,941 |
| 1,024 | 254,604 | **284,976** | 19,673 |
| 4,096 | **547,316** | 448,838 | 71,848 |
| 8,192 | **599,093** | 362,181 | 128,335 |

[逐次计时](benchmarks/six.csv) · [测量方法](benchmarks/README.md#6v6-三后端训练) · [单步延迟](benchmarks/README.md#受限-6v6-单步延迟) · [CUDA 与 Triton 源码](extras/openseer/README.md)

### 1v1 · 三种 GPU 后端

512 局并行，6 个种子。每个种子训练 2,097,152 步，对固定对手换边评测 4,096 局。

| 后端 | 训练步/秒 | 初始得分率 | 最终得分率 |
| --- | ---: | ---: | ---: |
| SeerJAX | 9,899,623 | 60.91% | 81.88% |
| SeerCUDA | 9,879,810 | 60.91% | 81.89% |
| SeerTriton | 10,296,636 | 60.91% | 81.88% |

[逐种子数据](benchmarks/duel.csv) · [1v1 模拟吞吐](benchmarks/scaling.md) · [CUDA 与 Triton 源码](extras/duel/README.md)

<details>
<summary>历史对照 · seerjax-v1 与 OpenSeer、Fight Lab</summary>

| 6v6 训练 | 并行局数 | seerjax-v1 步/秒 | 对照组步/秒 | 倍率 |
| --- | ---: | ---: | ---: | ---: |
| OpenSeer · MLP | 128 | 109,661 | 40,352 | 2.72× |
| OpenSeer · MLP | 4,096 | 1,121,701 | 301,538 | 3.72× |
| Fight Lab · MLP | 128 | 160,505 | 3,935 | 40.79× |
| Fight Lab · Transformer | 128 | 5,399 | 2,002 | 2.70× |

早期引擎与对照组使用的规则和观测不同。[历史报告](benchmarks/historical.md)

</details>

## 策略排名

45 个最终策略参加 6v6 换边循环赛，共 126,720 局。**Belief-PPO + GNN** 排名第一，5,036 胜、106 平、490 负，得分率 **90.36%**。

![6v6 最终策略得分率，按 9 种算法和 5 种模型排列](benchmarks/figures/rankings.svg)

各策略训练步数不同，评测均为 5,632 局。胜计 1 分，平计 0.5 分，负计 0 分。粗体为每列最高分。[完整排名与训练步数](benchmarks/rankings.csv) · [赛制](benchmarks/README.md#策略联赛)

## 快速开始

Linux 或 WSL2，Python 3.12、uv 和支持 CUDA 13 的 NVIDIA 驱动。自带的双晨曦 2v2 无需账号或额外数据。

```bash
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/workspace/envs/venv/seer-jax}"
uv sync --locked --inexact --python 3.12
source "$UV_PROJECT_ENVIRONMENT/bin/activate"
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
python -m examples.battle
python -m examples.batched_env
```

第一个示例执行一步，第二个并行运行八场对局。运行 `python -m pytest -q` 验证引擎。

## 对战模式

| 场景 | 入口 | 所需数据 |
| --- | --- | --- |
| 固定阵容 2v2 | `rules.CALIBRATED` | 仓库自带 |
| 预设队伍 6v6 | `rules.PVP_6V6` | [精灵池、配装和技能快照](docs/data.md#原生快照) |
| 含选队与禁选的 6v6 | `rules.PVP_6V6` 和 `engine=rules.OPENSEER` | [完整图鉴和规则图](docs/data.md#完整图鉴) |

完整 6v6 支持[互禁、暗选首发和替补](seerjax/engine/bp.py)。自定义规则可参考[规则包示例](tests/test_engine.py)。[CUDA C++ 和 Triton](extras/README.md) 另提供固定 1v1 和受限 6v6 实现。

## 致谢

感谢 [OpenSeer](https://github.com/hmty-CHEN/OpenSeer) 的作者与贡献者。SeerJAX 的 `rules.OPENSEER` 以 [OpenSeer 1.3.16（9417bbca）](https://github.com/hmty-CHEN/OpenSeer/tree/9417bbcae01e0ecd09f126341796a0c12c3705bf) 为基础，将对战判定、图鉴、配装和观测移植到 JAX CUDA。

自博弈训练方法参考了 [PokeJAX](https://arxiv.org/abs/2603.12145)。感谢 [Seer Fight Lab](https://github.com/delightedMaster/seer-fight-lab/tree/8b8b9b43446cecbf4f7f30568ac2ca657e1c08c3)、[DeepSee-R](https://github.com/twangrbag/DeepSee-R/tree/506749fd23a7d5f425b01c82121bbfb3a06aa192/sim) 和 [AstraSeer](https://github.com/Yozakur4/AstraSeer/tree/7a6ce6b18c7f33d6cb22cbc375ffe224321ca97e) 的作者与贡献者。

## 许可与来源

本项目原创部分采用 [PolyForm Noncommercial 1.0.0](LICENSE)。OpenSeer 相关移植与来源见 [NOTICE](tools/openseer/NOTICE) 和 [Apache 2.0 许可](tools/openseer/LICENSE.OpenSeer)。感谢 [SeerAPI](https://github.com/SeerAPI) 提供公开规则资料。外部数据、游戏名称及相关内容的权利归各自权利人所有。
