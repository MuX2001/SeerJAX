# SeerJAX

> [!WARNING]
> **免责声明与项目立场**
>
> SeerJAX 是非官方、非商业的离线对战模拟引擎，供游戏机制研究、高性能计算和学术交流使用。项目与《赛尔号》官方及其运营方无关联。
>
> **我们不支持以任何深度学习、强化学习或自动化决策方法参与公开线上 PvP 对战。** 请尊重公平竞技和其他玩家的游戏体验。
>
> 本公开仓库仅提供离线引擎及必要接口，不提供智能体训练代码、模型实现、预训练权重、策略评估工具或线上对战接入与测试接口。仓库内的测试只验证离线引擎行为。

[English](README.en.md) · [对战 API](docs/api.md) · [6v6 数据准备](docs/data.md)

SeerJAX 在 NVIDIA GPU 上用 JAX 并行模拟《赛尔号》对战。每场对局有独立的随机种子、行动阶段和终局状态，整批对局共享编译后的规则表。你可以从自带的 2v2 对局开始，查看一次出招如何改变双方的状态。

## 运行第一场 2v2

使用 Linux x86-64 或 WSL2、Python 3.12、uv 和支持 CUDA 13 的 NVIDIA 驱动。以下命令从仓库根目录执行。可先设置 `UV_PROJECT_ENVIRONMENT` 指向已有的外部项目环境。

```bash
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/workspace/envs/venv/seer-jax}"
uv sync --locked --inexact --python 3.12
source "$UV_PROJECT_ENVIRONMENT/bin/activate"
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
python -m examples.battle
python -m examples.batched_env
```

两个示例均使用内置阵容，无需账号或额外数据。第一个示例让双方各选一个合法动作，打印回合数、奖励和终局标志。第二个示例并行推进八场对局，保留每场最近六个回合的公开历史。首次执行时 JAX 会编译 CUDA 程序。

## 选择场景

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

## 致谢

感谢 [OpenSeer](https://github.com/hmty-CHEN/OpenSeer) 的作者与贡献者。SeerJAX 的 `rules.OPENSEER` 以 [OpenSeer 1.3.16（9417bbca）](https://github.com/hmty-CHEN/OpenSeer/tree/9417bbcae01e0ecd09f126341796a0c12c3705bf) 为基础，将对战判定、图鉴、配装和观测移植到 JAX CUDA。

也感谢 [PokeJAX](https://arxiv.org/abs/2603.12145)、[Seer Fight Lab](https://github.com/delightedMaster/seer-fight-lab/tree/8b8b9b43446cecbf4f7f30568ac2ca657e1c08c3)、[DeepSee-R](https://github.com/twangrbag/DeepSee-R/tree/506749fd23a7d5f425b01c82121bbfb3a06aa192/sim) 和 [AstraSeer](https://github.com/Yozakur4/AstraSeer/tree/7a6ce6b18c7f33d6cb22cbc375ffe224321ca97e) 的作者与贡献者。

## 许可与来源

本项目原创部分采用 [PolyForm Noncommercial 1.0.0](LICENSE)。OpenSeer 相关移植与来源见 [NOTICE](tools/openseer/NOTICE) 和 [Apache 2.0 许可](tools/openseer/LICENSE.OpenSeer)。感谢 [SeerAPI](https://github.com/SeerAPI) 提供公开规则资料。外部数据、游戏名称及相关内容的权利归各自权利人所有。
