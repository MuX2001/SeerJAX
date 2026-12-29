<h1 align="center">SeerJAX</h1>

> [!WARNING]
> **免责声明与项目立场**
>
> SeerJAX 是非官方、非商业的离线对战模拟引擎，供游戏机制研究、高性能计算和学术交流使用。项目与《赛尔号》官方及其运营方无关联。
>
> **我们不支持以任何深度学习、强化学习或自动化决策方法参与公开线上 PvP 对战。** 请尊重公平竞技和其他玩家的游戏体验。
>
> 本公开仓库仅提供离线引擎及必要接口，不提供智能体训练代码、模型实现、预训练权重、策略评估工具或线上对战接入与测试接口。仓库内的测试只验证离线引擎行为。

<p align="center">
  <strong>基于 JAX 的《赛尔号》PvP 自博弈训练框架</strong> · 离线引擎公开版
</p>

<p align="center">
  <strong>简体中文</strong> · <a href="README.en.md">English</a> &nbsp;|&nbsp;
  <a href="#快速开始">快速开始</a> ·
  <a href="docs/data.md">6v6 数据准备</a> ·
  <a href="docs/api.md">对战 API</a> ·
  <a href="#性能对比">性能对比</a>
</p>

SeerJAX 用 JAX 在 NVIDIA GPU 上并行模拟《赛尔号》对战。组队、禁选、回合结算和自动重开都在 GPU 上完成。每场对局有独立的随机种子、行动阶段和终局状态，整批对局共享编译后的规则表。

<!-- BEGIN ARCHITECTURE FIGURE -->
[![SeerJAX 系统架构，展示对战数据、规则建模以及 GPU 上的并行自博弈与 PPO 策略训练](architecture.png)](architecture.png)
<!-- END ARCHITECTURE FIGURE -->

*原图展示完整研究流程。公开版包含离线对战引擎与扩展接口，图中的自博弈训练和策略更新仅用于说明研究背景。*

<p align="center">
  <strong>完整 OpenSeer 规则 · 6v6 自博弈训练</strong><br>
  并行 8,192 场 · SeerJAX GPU <strong>280,783 步/秒</strong> · OpenSeer 原生 16 线程 <strong>216,735 步/秒</strong>
</p>

<p align="center">
  <a href="architecture.png">查看原图</a> ·
  <a href="docs/stack.html">交互架构图（在本地仓库打开）</a> ·
  <a href="#性能对比">训练吞吐</a> ·
  <a href="extras/README.md">CUDA C++ 与 Triton</a>
</p>

两边在同一张 RTX 5060 Ti 上运行相同的 JAX MLP 和 PPO 更新。原版在 128、1,024 和 4,096 路时训练更快。8,192 路时，移植版的训练吞吐为同批量原版的 **1.30 倍**。若各取四档中的最高吞吐，移植版为原版的 **1.10 倍**。[查看实测结果与计时范围](benchmarks/README.md)

## 快速开始

先运行自带的 **双晨曦 2v2**，无需账号或额外数据。

使用 Linux x86-64 或 WSL2、Python 3.12、uv 和支持 CUDA 13 的 NVIDIA 驱动。以下命令从仓库根目录执行。可先设置 `UV_PROJECT_ENVIRONMENT` 指向已有的外部项目环境。

```bash
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/workspace/envs/venv/seer-jax}"
uv sync --locked --inexact --python 3.12
source "$UV_PROJECT_ENVIRONMENT/bin/activate"
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
python -m examples.battle
python -m examples.batched_env
```

第一个示例让双方各选一个合法动作，打印回合数、奖励和终局标志。第二个示例并行推进八场对局，保留每场最近六个回合的公开历史。首次执行时 JAX 会编译 CUDA 程序。

## 选择场景

OpenSeer 6v6 加载[完整图鉴和装备表](docs/data.md#完整图鉴)。双方从各自仓库选择 6 至 12 套培养方案，选择全队装备，再[互禁、暗选首发和替补](seerjax/engine/bp.py)。首次使用需离线生成规则表。

| 场景 | 入口 | 所需数据 |
| --- | --- | --- |
| 固定阵容 2v2 | `rules.CALIBRATED` | 仓库自带 |
| 预设队伍 6v6 | `rules.PVP_6V6` | [精灵池、配装和技能快照](docs/data.md#原生快照) |
| 含选队与禁选的 6v6 | `rules.PVP_6V6` 和 `engine=rules.OPENSEER` | [完整图鉴和规则图](docs/data.md#完整图鉴) |

- [单局接口](seerjax/battle.py)提供初始化、分席观测、合法动作、对战推进与重开。
- [批量环境](seerjax/env.py)只重开已结束的对局。终局奖励和标志仍保留在本步的返回值中。
- [扩展接口](seerjax/interfaces.py)只声明模型、策略和算法的输入输出类型，具体实现由使用者提供。
- [规则编译器](seerjax/engine/)支持自定义阵容和事件处理器。[独立规则包测试](tests/test_engine.py)演示了如何构造一个小型场景。

## 验证引擎

在上面的环境中运行 `python -m pytest -q`。未安装可选快照时，相应的数据测试会跳过。运行时要求 NVIDIA CUDA，无 CPU 回退路径。

## 可选 GPU 实现

[CUDA C++ 与 Triton 源码](extras/README.md)提供固定 1v1 和受限 6v6 规则程序的独立实现。1v1 也可通过 JAX FFI 调用。完整图鉴请使用上面的 `rules.OPENSEER` 和 [JAX CUDA 规则移植](seerjax/full/)。

## 性能对比

### 完整 OpenSeer 规则下的 6v6 训练

![完整图鉴移植版和原生 OpenSeer 接入同一套 JAX PPO 后的训练吞吐](benchmarks/figures/throughput.svg)

本次对照固定 OpenSeer 1.3.16（`9417bbca`）。两边实时选招、结算对战，从同一初态池轮换重开，并更新策略。原版用 i5-12600KF 的 8 或 16 个线程执行对战，计入与 GPU 的双向传输。移植版在 GPU 上完成训练循环。计时排除组队、禁选、初态池生成、编译和预热。

[训练与引擎分项结果](benchmarks/README.md) · [各随机种子的计时](benchmarks/training.csv) · [移植一致性验证](benchmarks/fidelity.md) · [固定 1v1 多后端对比](benchmarks/scaling.md)

### 原引擎 `seerjax-v1` 的历史训练结果

完整移植前，原引擎在 128 和 4,096 场并行时，训练吞吐分别为 OpenSeer 原生环境接入 JAX PPO 的 **2.72×** 和 **3.72×**。当时双方的规则、观测和重开方式有差异。[历史报告](benchmarks/historical.md)也保留了连续模拟与 Fight Lab 对照。

以下两组 Fight Lab 对照均在 2026 年 12 月 29 日并行运行 **128 场 6v6**。每组内两边共用精灵池、首批阵容和对战种子。

| 对照条件 | SeerJAX（步/秒） | Fight Lab（步/秒） | 吞吐比 |
| --- | ---: | ---: | ---: |
| 同一套 JAX MLP + PPO，16 种精灵、102 套配装 | 160,505 | 3,935 | **40.79×** |
| 同规模 Transformer，21 种精灵、116 套配装 | 5,399 | 2,002 | **2.70×** |

第一组共用 GPU 上的 JAX 策略和 PPO 更新。第二组分别使用 JAX PPO 和 Fight Lab 原生 PyTorch PPO，两个 BF16 Transformer 各有 966,018 个参数。两组中 Fight Lab 均使用 8 个 Node.js 进程在 CPU 上模拟对战，计时包含进程通信和设备传输。

测试机使用单张 RTX 5060 Ti、i5-12600KF 和 WSL2。每轮采样 128 场 × 64 步，执行 2 个 PPO epoch。每个窗口运行 4 轮并等待 GPU 完成。编译和 3 个预热窗口结束后，连续计时 31 个窗口，共 **1,015,808 步**。

一次对局推进计一步，双方合计一步。总吞吐按总步数除以总耗时计算，涵盖组队与重开、动作采样、对战、优势估计和参数更新。两边的规则、观测和对局轨迹有差异。这些数据只反映上述训练系统的吞吐，无法据此推断单独的引擎速度、OpenSeer 移植版性能或策略强度。公开版不含复现训练所需的代码。

[反馈问题](https://github.com/MuX2001/SeerJAX/issues)

## 致谢

感谢 [OpenSeer](https://github.com/hmty-CHEN/OpenSeer) 的作者与贡献者。SeerJAX 的 `rules.OPENSEER` 以 [OpenSeer 1.3.16（9417bbca）](https://github.com/hmty-CHEN/OpenSeer/tree/9417bbcae01e0ecd09f126341796a0c12c3705bf) 为基础，将对战判定、图鉴、配装和观测移植到 JAX CUDA。

自博弈训练方法参考了 [PokeJAX](https://arxiv.org/abs/2603.12145)。感谢 [Seer Fight Lab](https://github.com/delightedMaster/seer-fight-lab/tree/8b8b9b43446cecbf4f7f30568ac2ca657e1c08c3)、[DeepSee-R](https://github.com/twangrbag/DeepSee-R/tree/506749fd23a7d5f425b01c82121bbfb3a06aa192/sim) 和 [AstraSeer](https://github.com/Yozakur4/AstraSeer/tree/7a6ce6b18c7f33d6cb22cbc375ffe224321ca97e) 的作者与贡献者。

## 许可与来源

本项目原创部分采用 [PolyForm Noncommercial 1.0.0](LICENSE)。OpenSeer 相关移植与来源见 [NOTICE](tools/openseer/NOTICE) 和 [Apache 2.0 许可](tools/openseer/LICENSE.OpenSeer)。感谢 [SeerAPI](https://github.com/SeerAPI) 提供公开规则资料。外部数据、游戏名称及相关内容的权利归各自权利人所有。
