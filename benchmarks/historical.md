# 6v6 历史吞吐对照

**连续模拟时，原生 OpenSeer 在两种并行规模下都更快。加入逐步观测、选招和参数更新后，SeerJAX 全 GPU 流程的吞吐更高。** 两项实验计入的工作不同，倍率方向也不同。

2026 年 12 月 29 日，单张 GeForce RTX 5060 Ti、Intel Core i5-12600KF、WSL2、JAX 0.12.2。SeerJAX 使用当时的原引擎 `seerjax-v1`。OpenSeer 使用 1.3.16（`9417bbca`）原生 C++ 环境。**这些数据不能代表当前完整图鉴移植版的性能。**

一场对局推进一次计一个联合步，双方合计一步，补位另计一步。表内吞吐单位均为步/秒，按计时总步数除以总耗时计算，排除编译、初始组队和预热。共享主机有波动，以下保留全部主测轮次。[下载 34 条汇总记录](historical.csv)

## 原生 OpenSeer 与 SeerJAX 连续模拟

每次重开从共用的预抽队库抽队，两边在各自引擎内均匀抽取合法动作，最多 49 回合。不逐步导出完整观测，不做模型推理或参数更新。额外列出 SeerJAX 每次重新按权重组队的结果。末列为 **OpenSeer 16 线程 ÷ SeerJAX 预抽队库**，横线表示该轮未测。

| 并行局数 | 轮次 | SeerJAX 预抽 | SeerJAX 即时 | OpenSeer 1 线程 | 8 线程 | 16 线程 | 吞吐比 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 121,094 | 111,234 | 451,622 | 3,016,587 | 4,786,305 | 39.53× |
| 128 | 2 | 120,919 | — | — | — | 4,291,545 | 35.49× |
| 128 | 3 | 118,556 | 114,331 | 475,514 | 2,958,519 | 4,042,050 | 34.09× |
| 4,096 | 1 | 1,404,705 | 877,677 | 343,575 | 1,622,755 | 2,192,992 | 1.56× |
| 4,096 | 2 | 1,410,029 | — | — | — | 3,809,787 | 2.70× |
| 4,096 | 3 | 1,390,372 | 914,564 | 458,117 | 2,991,484 | 4,188,685 | 3.01× |

三轮比值的中位数分别为 **35.49×** 和 **2.70×**。种子为 20261229，每轮预热 1 窗、计时 5 窗。128 路每窗每局 1,024 步，4,096 路每窗每局 128 步。首批阵容来自同一精灵池，含 24 种精灵、130 套可选配装。双方的药剂、先手规则和随机流有差异，无法逐步对齐对局轨迹。

## 原生 OpenSeer 接入同一套 JAX PPO

两边共用首批阵容、种子 42 和 35,854 参数的 JAX MLP。计时包含观测、选招、对战、重开、优势估计和参数更新。OpenSeer 的 CPU 环境接入同一套 GPU 选招和更新流程，另计入 C++ 特征转换和设备间传输。上游独立训练器未参与测量。

| 并行局数 | SeerJAX | OpenSeer 8 线程 | OpenSeer 16 线程 | SeerJAX ÷ 较快的 OpenSeer 配置 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 109,661 | 40,352 | 38,218 | **2.72×** |
| 4,096 | 1,121,701 | 286,472 | 301,538 | **3.72×** |

表中采用优化队内排序和分批重开后的完整复测结果，覆盖两个规模和两档线程配置。更早的测量使用旧重开逻辑，后续训练器变更后只复核了部分配置。

精灵池仍为 24 种、130 套。每次采样 64 步，做两轮整批更新。预热 2 窗、计时 7 窗，每组分别计 229,376 和 1,835,008 步。SeerJAX 按权重重新组队，OpenSeer 从预抽队库重开。双方规则和观测字段有差异。

## Fight Lab 对照

Fight Lab（`8b8b9b43`）使用 8 个 Node.js 进程在 CPU 上推进对局，计时包含进程通信和设备传输。每组共用首批阵容和对战种子。两组的精灵池规模不同。

| 端到端训练条件 | 精灵种数 / 配装数 | SeerJAX | Fight Lab | SeerJAX ÷ Fight Lab |
| --- | ---: | ---: | ---: | ---: |
| 共用 JAX MLP 和 PPO | 16 / 102 | 160,505 | 3,935 | **40.79×** |
| 同规模 Transformer，JAX PPO 对原生 PyTorch PPO | 21 / 116 | 5,399 | 2,002 | **2.70×** |

两个 Transformer 均使用 BF16，各有 966,018 个参数。每窗运行 4 轮，每轮 128 场 × 64 步、2 个 PPO epoch。预热 3 窗、计时 31 窗，每组共 1,015,808 步。两边的规则、观测与后续对局轨迹有差异。端到端数据无法单独衡量引擎速度或策略强度，公开仓库不包含训练实现。

## 数据说明

CSV 每行对应一个系统在一个规模下的一轮测量。`sim_threads` 为原生 OpenSeer 对战线程数，`node_workers` 为 Fight Lab 进程数。`restart_pool` 中的 `presampled` 表示预抽队库，`weighted` 表示按权重即时组队。空白表示不适用或未单列。Fight Lab 对照的原始汇总将秒数与步速分别舍入至毫秒和整数，直接用表内秒数复算可能有微小差异。

## English summary

These 2026-12-29 results cover the original SeerJAX engine. They predate the full OpenSeer GPU port. One step advances one match for both seats. Compilation and warm-up are excluded.

- With random legal actions and a shared pool of preselected teams, native OpenSeer on 16 CPU threads delivered **35.49×** and **2.70×** the SeerJAX simulation throughput at 128 and 4,096 parallel matches, respectively. These are medians of three paired ratios.
- Including observations, transfers and the same JAX PPO updates, the all-GPU SeerJAX pipeline delivered **2.72×** and **3.72×** the throughput of the faster OpenSeer configuration at each scale.
- Against Fight Lab at 128 matches, SeerJAX delivered **40.79×** the throughput with a shared JAX MLP and **2.70×** with equal-sized Transformers. Rules, observations and reset behavior differed across systems. Training throughput alone cannot establish simulation speed or policy strength.
