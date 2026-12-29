# 固定 1v1 的 CUDA 与 Triton 实现

[CUDA C++](duel.cu) 和 [Triton](triton_duel.py) 分别实现同一场离线对战。甲方为 4853（技能 29216、29229），乙方为 4685（技能 10054、20001）。每方只有两个技能和跳过。这个例子使用固定属性与效果，无需外部图鉴，不含组队、禁选、换人或药剂。完整 2v2 和 6v6 请使用[主引擎](../../README.md)。

以下命令均在仓库根目录执行，要求 Linux 或 WSL2 和 NVIDIA GPU。两个 Python 环境可以独立使用。

## 在 JAX 中调用 CUDA

使用主项目的 JAX CUDA 13 环境，需要环境自带的 `nvcc`、CUDA 头文件和系统的 `g++`。示例通过 [JAX FFI](jax_ffi.py) 在 XLA 的 CUDA 流中执行，编译产物留在临时目录。

```bash
export JAX_PLATFORMS=cuda
export TMPDIR="${TMPDIR:-$HOME/workspace/scratch}"
mkdir -p "$TMPDIR"
python -B -m extras.duel.jax_ffi
```

## 在 PyTorch 中运行 Triton

另用安装了 CUDA 版 PyTorch 和 Triton 的环境，主引擎无需这两个依赖。验证环境为 Python 3.11、PyTorch 2.7.1+cu128 和 Triton 3.3.1。

```bash
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$HOME/workspace/.cache/triton}"
python -B -m extras.duel
```

可选地，将 CUDA 源码编译成独立共享库，用相同的张量逐项核对两种实现的每步事件和最终状态。设置 `NVCC` 为 CUDA 编译器的可执行路径，或使用 PATH 中的 `nvcc`。

```bash
export TMPDIR="${TMPDIR:-$HOME/workspace/scratch}"
mkdir -p "$TMPDIR"
work=$(mktemp -d "$TMPDIR/seerjax-duel.XXXXXXXX")
"${NVCC:-nvcc}" -std=c++17 -O3 -arch=native -Xcompiler -fPIC --shared \
    extras/duel/duel.cu -o "$work/duel.so"
python -B -m extras.duel --cuda "$work/duel.so"
```

## 输入与输出

使用 [OPENING](./__init__.py) 或上一轮返回的合法状态。所有缓冲区均为行优先、连续的 CUDA `int32`，批量大小 B 和步数 T 为正整数。

- 状态为 `[B, 23]`。第 0 列是回合，1–2 为双方体力，3–6 为技能 PP，7–11 为能力等级，12–16 为效果，17–18 为随机数状态低位和高位，19–20 为双方合法动作位图，21–22 为已完成局数和甲方累计奖励。
- 动作为 `[T, B, 2]`。两列分别是甲乙双方的动作，0、1 表示技能，11 表示跳过。无效或耗尽 PP 的技能按跳过处理。直接调用 CUDA 接口时，动作指针必须按 8 字节对齐。
- 任一方体力归零或第 49 回合结束后自动重开，保留随机数状态和累计值。[JAX 接口](jax_ffi.py) 的 `advance(state, actions)` 返回新状态。
- [PyTorch 接口](torch_api.py) 的 `advance(state, actions, trace=True)` 返回新状态和重开前的 `[T, B, 36]` 事件。事件的 21–22 列记录该步是否结束及甲方奖励。默认关闭事件，第二个返回值为 `None`。传入 `cuda=库路径` 可选择 CUDA 内核。

## English

The two GPU kernels simulate a single fixed matchup with two moves per side and a pass action. No catalog is required. Use the first command block to run CUDA through JAX FFI. Use the second in a separate CUDA PyTorch and Triton environment. The third compiles the CUDA library and compares every event and final state field on identical inputs.

Pass contiguous CUDA int32 state `[B, 23]` and joint actions `[T, B, 2]` with IDs 0, 1 or 11. A knockout or the end of turn 49 starts another duel. See [the example](./__main__.py) for the optional pre-reset events.
