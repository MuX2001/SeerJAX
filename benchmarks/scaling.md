# 固定 1v1 的批量吞吐

**单局时原生 OpenSeer CPU 更快。并行局数足够多时，三种专为这场对战编写的 GPU 实现都超过了 CPU。** 这组数据来自 2026 年 12 月 29 日的历史版本，仅覆盖固定的 1v1。它不能说明完整 6v6 移植版的速度。[公开示例](../extras/duel/README.md)已调整动作合法性检查与调用方式，以下数字也不能直接用于估算示例耗时。

每局双方合计推进一次算一个联合步。横轴 B 是并行局数，纵轴是每秒百万联合步。两轴均为对数刻度，上下图的纵轴范围不同。

- **T = 1** 每次调用只推进一步，随后等待整批完成。
- **T = 64** 每次调用按预置动作连续推进 64 步，中间无需向主机交付观测或等待选招。每次调用的固定开销可以分摊到更多步。

![独立复测中，原生 OpenSeer CPU、纯 JAX、CUDA 和 Triton 的批量吞吐。上图为单步调用，下图为连续 64 步。](figures/scaling.svg)

图中保留了独立复测的所有实测点。T = 1、B = 128 时，CPU 首测选用 12 线程，吞吐为 8.07 百万步/秒。复测选用 16 线程，吞吐降至 0.11 百万步/秒。线程选择和共享主机的调度波动都会影响结果。[下载首测和复测的 272 条汇总记录](scaling.csv)

## 从多大的批量开始领先

下表给出首测和复测中共同满足条件的最小实测 B。要求该点和紧随其后的实测点，GPU 相对 CPU 的配对速度比 95% 置信区间下界在两次测量中均大于 1。这个判据可以减少单个异常点的影响，实际交叉位置仍会随机器、输入和线程数变化。

| 每次调用步数 | 纯 JAX | CUDA | Triton |
| --- | ---: | ---: | ---: |
| 1 | 12,288 | 512 | 1,024 |
| 64 | 512 | 32 | 32 |

## 并行 16,384 局的独立复测

每批耗时包含所有 B 局的 T 步。CPU 在 T = 1 时使用 12 线程，在 T = 64 时使用 16 线程。

| T | 后端 | 每批 p50 / p95（μs） | 吞吐（百万步/秒） | 相对 CPU 的配对速度比 [95% 区间] |
| ---: | --- | ---: | ---: | ---: |
| 1 | OpenSeer CPU | 2,618.5 / 2,905.7 | 6.26 | 1.00× |
| 1 | 纯 JAX | 1,275.0 / 1,424.3 | 12.85 | 2.10× [1.91, 9.55] |
| 1 | CUDA | 33.4 / 93.2 | 490.82 | 77.89× [71.06, 103.77] |
| 1 | Triton | 56.8 / 103.8 | 288.47 | 46.25× [38.25, 52.03] |
| 64 | OpenSeer CPU | 62,209.6 / 66,861.7 | 16.86 | 1.00× |
| 64 | 纯 JAX | 1,603.4 / 1,714.4 | 653.99 | 41.97× [36.74, 42.39] |
| 64 | CUDA | 100.2 / 335.1 | 10,466.40 | 620.23× [470.25, 669.26] |
| 64 | Triton | 148.1 / 291.0 | 7,078.13 | 441.86× [237.06, 567.34] |

## 测量方法

**对战范围。** 梅赫维特（4853）可用七重沙海、珏书或跳过，云盈（4685）可用旋风、缩头或跳过。四种实现使用相同的初态、随机种子和预先生成的合法动作。每步处理出手顺序、技能及效果结算、PP、随机数、合法动作掩码和胜负。击倒或到达 49 回合上限时自动重开。无替补、药剂、组队、完整观测或策略推理。计时前，三种 GPU 实现各自对照原生引擎核验了 69,697 个联合步，逐步事件的 36 列和终态的 23 列整数完全一致。

**运行环境。** WSL2，Intel Core i5-12600KF，单张 GeForce RTX 5060 Ti。原生 OpenSeer 1.3.16（`9417bbca`）用 C++ 和 OpenMP 按对局并行。每组独立预跑，从 1、2、4、6、8、10、12、16 中选择不超过 B 且耗时中位数最低的线程数。GPU 使用纯 JAX 0.12.2、独立 CUDA C++（NVCC 13.5）或 Triton 3.3.1。

**计时。** 初态和动作预先放在执行设备上。预热后，各后端在独立进程中交错运行 11 轮，每轮随机排列顺序。同步墙钟时间包括启动、必要的数据重排和结果写回，排除编译、调优、初次上传和每次计时前的初态恢复。每轮每个后端剔除首个调用，再按工作量保留 1、3 或 7 次调用。

**CSV 字段。** `run` 区分首测 `initial` 和独立进程复测 `repeat`。`batch` 和 `steps_per_call` 分别是 B 和 T。`backend` 标识后端，`cpu_threads` 记录该组 CPU 基线的线程数。

- `wall_p50_us` 是各轮耗时中位数的中位数，`wall_p95_us` 是所有保留调用的第 95 百分位。两者单位均为微秒。
- `million_steps_s` 按 `B × T / wall_p50_us` 计算。
- `vs_cpu` 先用同一轮的 CPU 耗时中位数除以目标后端耗时中位数，再对 11 个比值取中位数，因此可能与表中两项吞吐直接相除的结果不同。`vs_cpu_lo95` 和 `vs_cpu_hi95` 来自按轮配对、有放回重采样 20,000 次的百分位区间，仅反映计时波动。

## English summary

Native OpenSeer led at batch one. With preloaded legal actions, the first batch sizes that met the two-point speedup criterion in both runs were **12,288 / 512 / 1,024** for pure JAX / CUDA / Triton at one step per call. At 64 steps per call, they were **512 / 32 / 32**. The longer call requires no intermediate host observations or action selection.

The chart shows the independent repeat. The CSV includes both runs. Throughput counts joint steps for both seats together. These historical GPU implementations specialize in one fixed duel. The results do not establish performance for the full 6v6 port or the revised public examples.
