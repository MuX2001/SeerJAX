# 离线对战 API

在仓库根目录激活 Python 3.12 环境，使用 NVIDIA GPU。两个例子都只推进一步，使用自带的 2v2 固定阵容。运行 6v6 前请先[准备本地数据](data.md)。

```bash
export JAX_PLATFORMS=cuda
python -m examples.battle
python -m examples.batched_env
```

## 单局

[单局示例](../examples/battle.py)使用 `rules.CALIBRATED`。场景保存静态规则表，可在多局之间复用。

```python
import jax
from seerjax import battle, rules

game = battle.load_scenario(rules.CALIBRATED)
state = battle.reset(42, size=game.size, rules=game)
view = battle.observe(state)
actions = view.mask.argmax(axis=-1)
tr = jax.jit(battle.step)(state, actions)
```

双方各提交一个整数动作，示例取每方第一个允许的动作。继续对局时使用 `tr.state`。当 `tr.state.done` 为真时，保留终局结果，调用 `battle.restart(tr.state, seed=43)` 开始下一局。

## 批量对局

[批量示例](../examples/batched_env.py)使用同一场景并行推进八局。每局拥有独立的随机种子、回合计数和终局标志。

```python
from seerjax import env

arena = env.reset(game, seed=42, batch=8, history=True)
view = env.observe(arena)
next_arena, tr = jax.jit(env.step)(arena, view.mask.argmax(axis=-1))
```

**终局结果看 `tr`，继续推进用 `next_arena`。** 批量接口只重开已结束的对局，并清空对应历史。其他对局照常前进。即使 `next_arena.state.done` 全为假，`tr.state.done` 仍可能包含刚结束的对局。

初始种子可用 0 到 2³²−1 的 Python 整数或标量 `uint32` 数组。将初始化放进 `jax.jit` 时，固定场景、批量大小和历史开关，动态传入标量 `uint32` 种子。

## 张量与可见信息

`B` 表示对局数，`A` 为 `game.action_count`。席位 0 和 1 的动作编号可能在不同阶段有不同含义。始终使用当前观测的掩码。

| 字段 | 单局形状 | 批量形状 | 含义 |
| --- | --- | --- | --- |
| `view.mask` | `[2, A]` | `[B, 2, A]` | 各席位当前可选的动作 |
| `view.need` | `[2]` | `[B, 2]` | 该席位是否需要决策 |
| `actions` | `[2]` | `[B, 2]` | 两个席位的整数动作编号 |
| `tr.rewards` | `[2]` | `[B, 2]` | 这一步各席位的奖励 |
| `tr.invalid` | 标量 | `[B]` | 该局的联合输入是否被标记为非法 |
| `tr.state.done` | 标量 | `[B]` | 这一步后该局是否结束 |

- 当一方需要**补位**时，另一方可能有 `need=False`。仍需为该席位提交掩码允许的等待动作。禁选阶段也可能出现一方已停止选择的情况。
- 检查 `tr.invalid` 以发现**非法动作**。禁选阶段会将非法选择替换为首个合法动作，并继续处理本步，因此不要假设状态一定保持原样。
- 默认观测为 `battle.View`，包含 `features`、`mask`、`need`。单局可用 `jax.tree.map(lambda x: x[0], view)` 取席位 0 的紧凑观测，批量时改为 `x[:, 0]`。**只向各席位传递自己的视角。** 完整 `State` 和 `Arena` 包含双方隐藏信息。
- 开启 `history=True` 后，`env.observe` 返回 `entities.Entities`，包括场景、精灵、动作和最近六个已结算回合的**公开历史**。禁选和强制补位不会追加回合。完整图鉴场景可能附带共享候选表，读取时仅选本席位的数据。

## 扩展接口

[`seerjax.interfaces`](../seerjax/interfaces.py) 定义三个 Python `Protocol`。实现方自行指定参数、记忆和其他状态的 PyTree 结构，无记忆时可传 `None`。

| 调用 | 返回值 |
| --- | --- |
| `Model.init(key, example)` | 参数，`example` 是单席位观测样例 |
| `Model.apply(params, observation, memory, key)` | 输出、新记忆 |
| `Policy.act(params, observation, memory, key)` | 动作、新记忆、附加信息 |
| `Algorithm.update(state, trajectory, key)` | 新状态、指标 |

## English quick guide

Run the two commands above from the repository root with CUDA enabled. Both examples use the bundled 2v2 scenario. Submit one masked action per seat, including the required wait action when `need` is false. Give each seat only its own observation.

`battle.step` returns a transition and leaves terminal states intact. `env.step` returns the next batch and the original transition. Read rewards, invalid inputs and terminal flags from the transition. Continue with the next batch, where finished games have restarted. Set `history=True` for structured observations with six turns of public history. The extension interfaces are type declarations only.
