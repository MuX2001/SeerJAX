# 训练速度与策略排名

[English](#english) · [6v6 训练](#6v6-自博弈训练) · [6v6 后端](#6v6-三后端训练) · [1v1 后端](#1v1-三后端训练) · [策略排名](#策略联赛) · [6v6 单步](#受限-6v6-单步延迟) · [一致性](fidelity.md) · [历史对照](historical.md)

## 6v6 自博弈训练

[SeerJAX](https://github.com/MuX2001/SeerJAX/tree/84458a5da25d3a944bfedbb0c1c829f485f88b2a/seerjax/full) 与 [OpenSeer 1.3.16](https://github.com/hmty-CHEN/OpenSeer/tree/9417bbcae01e0ecd09f126341796a0c12c3705bf/engine) · 完整图鉴 · JAX PPO · RTX 5060 Ti + i5-12600KF

每局推进一次计一个联合步，补位另计。倍率为 SeerJAX 吞吐除以同档较快的 OpenSeer 吞吐。

![6v6 PPO 联合步/秒](figures/throughput.svg)

| 并行局数 | SeerJAX 步/秒 | OpenSeer 8 线程 | OpenSeer 16 线程 | 倍率 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 6,282 | 44,928 | 44,379 | 0.140× |
| 1,024 | 45,793 | 158,670 | 162,367 | 0.282× |
| 4,096 | 166,302 | 243,189 | 255,236 | 0.652× |
| 8,192 | 280,783 | 209,106 | 216,735 | 1.296× |

OpenSeer 领先前三档。8,192 局时 SeerJAX 领先 **29.6%**。比较各自峰值，差距为 **10.0%**。[计时数据](training.csv)

<details>
<summary>计时范围、配置与一致性检查</summary>

**测量范围**　从双方可见信息生成模型输入，实时为两个席位采样动作，执行对战判定、终局奖励、重开、优势估计和 PPO 参数更新。终局后每个并行位置轮换到初态池的下一场，保留刚结束的奖励和终局标志。两边都从已生成的 6v6 开局开始，计时不包含图鉴读取、组队、禁选、开局池生成、首次编译、预热和事后核对。

| 条件 | 配置 |
| --- | --- |
| 设备 | 2026-12-30，WSL2，单张 NVIDIA GeForce RTX 5060 Ti 16 GB，Intel Core i5-12600KF，NVIDIA 驱动 610.88，JAX 0.12.2 |
| 对战 | 固定上游版本 `9417bbca`，完整规则图。双方各 6 只，狂野规则，49 回合上限，`items=5`、`pots=2`，关闭主动跳过与撤退 |
| 初态池 | 对每个规模与种子生成一池合成对局。不同后端共享同一批阵容、房主和随机数初态。按种子打乱图鉴，循环选取首发、队员和装备。并行局数达到 1,024 时，1,953 种精灵均在池中担任过首发 |
| 策略 | 双席共享 MLP，686 维可见特征、64 个隐藏单元、18 个动作和一个价值输出，共 45,203 个参数。每步只从合法动作中采样，强制等待不计为有效决策 |
| 计时 | 种子 42、7、97。每个系统每个种子从相同初始权重独立学习。先运行 2 个预热窗口，再连续计时 5 个窗口。每窗采样 64 步并做 2 次全批 PPO 更新，每轮打乱三套配置的运行顺序 |
| 统计 | 等待 GPU 完成后停止计时。每格合并 3 个种子的 15 个计时窗口，总步数为并行局数 × 64 × 15，总步数除以总秒数得到吞吐。所有窗口均纳入 |

**对局与更新核对**　合并四档数据后，每个后端共计 12,902,400 个联合步，完成 370,342 场对局，产生 22,817,829 次有效席位决策。两个原生线程配置与 GPU 版逐步对照，双方动作和终局标志均一致，非法动作数为零。每个系统在每档并行规模下完成 30 次计时内参数更新，损失和最终参数均为有限值。单机短时测量会受系统调度影响，不能说明长期收敛速度或策略强度。

**实现差别**　原生环境用 C++ 在 CPU 上生成双方的观测，再由主机提取输入，上传到 GPU 选招并取回动作。移植版将规则、可见信息提取和策略计算放在 GPU 上，编译器可以省去未使用的观测字段。两边给策略的特征相同，生成和传输这些特征的成本不同。下方另列逐步生成完整观测时的吞吐。

[训练 CSV](training.csv) 每行对应一个并行规模、种子和系统。`steps_per_window` 为单窗联合步数，`window_1_ns` 至 `window_5_ns` 为计时窗口的实际耗时（纳秒）。`decisions` 和 `games` 分别统计有效席位决策与结束的对局，两项差异计数以 GPU 版同窗口结果为基准。表内没有预热数据。8,192 路单独启动进程，先编译样本打包操作再分配实测数据，以降低编译期间的显存峰值。

</details>

## 6v6 三后端训练

27 种精灵 · 134 套配装 · 142 个技能 · JAX PPO · 联合步/秒

| 并行局数 | SeerJAX | SeerCUDA | SeerTriton |
| ---: | ---: | ---: | ---: |
| 128 | 44,214 | **51,750** | 2,941 |
| 1,024 | 254,604 | **284,976** | 19,673 |
| 4,096 | **547,316** | 448,838 | 71,848 |
| 8,192 | **599,093** | 362,181 | 128,335 |

SeerCUDA 在 128 和 1,024 局领先，SeerJAX 在 4,096 和 8,192 局领先。[计时与对战统计](six.csv)

<details>
<summary>规则、训练配置与一致性检查</summary>

- **规则**　双方各抽六只，跳过禁选。支持换人、强制补位和药剂，最多 49 回合。技能实现、观测和重开方式均与完整图鉴测试不同。
- **后端**　SeerJAX 直接执行 JAX 对战逻辑。SeerCUDA 和 SeerTriton 通过 XLA FFI 调用[公开的 6v6 内核](../extras/openseer/README.md)。前者将规则编译成 CUDA C++ 设备函数，后者每组 32 局在 GPU 上解释执行 172,524 条指令组成的规则程序。
- **训练**　单卡 RTX 5060 Ti。双方共用 FP32 MLP，607 个输入特征，隐藏层宽度 64，18 个动作和一个价值输出，共 40,147 个参数。每个后端从相同权重和对局开始，分别执行自博弈和 PPO 更新。
- **计时**　预热两窗后重新初始化。每个种子运行五窗，每窗每局推进 64 步，再执行两次全批 PPO 更新。每窗随机排列后端顺序，串行运行，等待 GPU 完成后计时结束。吞吐按三个种子的总步数除以总耗时计算。计入观测、策略推理、数据布局转换、对战、终局奖励、重新抽队、优势估计和更新。
- **核对**　首批 1,024 局的随机合法动作测试中，三个后端每局 1,115 个输出字段逐位相同。计时期间，每个后端完成 12,902,400 个联合步，结束 238,453 场对局。所有动作、终局标志和奖励逐步一致，非法动作数为零。

</details>

## 1v1 三后端训练

[梅赫维特对云盈](../extras/duel/README.md) · 512 局并行 · 6 个种子 · 每个种子训练 2,097,152 步

| 后端 | 训练步/秒 | 初始得分率 | 最终得分率 |
| --- | ---: | ---: | ---: |
| SeerJAX | 9,899,623 | 60.91% | 81.88% |
| SeerCUDA | 9,879,810 | 60.91% | 81.89% |
| SeerTriton | 10,296,636 | 60.91% | 81.88% |

最终得分率相差不到 **0.02 个百分点**。三组吞吐比的 95% 置信区间均包含 1。[训练与胜平负](duel.csv) · [模拟吞吐](scaling.md)

<details>
<summary>训练、换边评测与统计方法</summary>

双方各有两个技能，也可跳过。SeerJAX 用纯 JAX 结算，SeerCUDA 和 SeerTriton 通过 XLA FFI 执行各自的内核。三组共用 JAX PPO。

- **训练**　RTX 5060 Ti，512 局 × 64 步 × 64 轮。每轮打乱样本，分两遍更新，共 1,024 次参数更新。每个种子从相同权重开始，对手按固定分布出招。
- **计时**　六个种子轮换全部六种执行顺序，各后端独立进程串行运行。预热六轮后恢复初态，每四轮同步计时。吞吐为总步数除以总训练秒数，含策略采样、对战、重开、优势估计和更新，排除编译与评测。
- **评测**　训练前后各用相同的 2,048 个独立场景换边，每个后端每次共 24,576 局。得分率为（胜局 + 平局 × 0.5）÷ 总局数。
- **波动**　按种子配对重采样 20,000 次，估计吞吐比中位数的 95% 置信区间。最后一组 JAX 进程出现一次 XLA 设备计时告警，表中保留全部结果，采用同步墙钟计时。

</details>

## 策略联赛

![6v6 策略得分率](figures/rankings.svg)

OpenSeer 竞技 6v6 · 9 种算法 × 5 种模型 · 990 组对阵 · 126,720 局

- **训练**　各组共用阵容库，独立训练至验证奖励趋稳，冻结最后通过复核的策略。训练步数各异。
- **赛制**　每个策略对阵 44 个对手，每对用 64 个种子换边，共 5,632 局。
- **得分率**　（胜局 + 0.5 × 平局）÷ 总局数。粗体为每列最高分。

[完整排名、胜平负与训练步数](rankings.csv)

## 受限 6v6 单步延迟

| 每批 1,024 局 | SeerJAX | SeerCUDA | SeerTriton |
| --- | ---: | ---: | ---: |
| 32 局换人 | 3.818 ms | 2.819 ms | 50.705 ms |
| 全部换人 | 5.035 ms | 3.049 ms | 52.699 ms |

2026 年 12 月 29 日，[受限规则](../extras/openseer/README.md)，27 种精灵、134 套配装。两组均有 32 局触发换入自动出招。每批按原序执行合法性检查和一步结算，包含同步，不含策略推理和更新。每组取三个进程各 15 轮的耗时中位数，再取三个进程的中位数。

## 对战与观测分项

这两项使用预先生成的合法动作，单独测量对战吞吐。**两项的所有实测规模中，原生多线程均领先。** 下表的比值以移植版为分母，表示最快原生配置的吞吐是 GPU 版的多少倍。

### 连续推进（联合步/秒）

| 并行局数 | SeerJAX GPU | 原生 1 线程 | 原生 8 线程 | 原生 16 线程 | 最快原生 ÷ 移植版 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 6,736 | 501,788 | 979,457 | 481,489 | 145.41× |
| 512 | 27,370 | 688,096 | 2,088,034 | 1,190,445 | 76.29× |
| 1,024 | 52,391 | 671,881 | 2,856,038 | 2,114,464 | 54.51× |
| 4,096 | 195,601 | 675,835 | 3,552,556 | 4,278,992 | 21.88× |
| 8,192 | 349,497 | 686,908 | 3,825,161 | 4,785,189 | 13.69× |
| 16,384 | 542,898 | 687,885 | 3,951,654 | 4,855,881 | 8.94× |

### 每步生成双方观测（联合步/秒）

| 并行局数 | SeerJAX GPU | 原生 1 线程 | 原生 8 线程 | 原生 16 线程 | 最快原生 ÷ 移植版 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 6,431 | 245,509 | 496,929 | 335,678 | 77.27× |
| 512 | 24,430 | 238,679 | 1,004,308 | 832,991 | 41.11× |
| 1,024 | 44,347 | 238,179 | 883,398 | 1,040,533 | 23.46× |
| 4,096 | 148,584 | 240,819 | 953,298 | 1,024,669 | 6.90× |
| 8,192 | 224,912 | 242,765 | 981,141 | 1,033,369 | 4.59× |
| 16,384 | 296,113 | 242,082 | 1,010,142 | 1,063,304 | 3.59× |

**动作与状态**　两项复用 18 组输入，每组从同一批 6v6 初态开始，连续回放 8 个联合步。种子 7、52、97，按席位从合法动作中均匀抽取。每个规模、每个种子先核对开局和每一步的联合动作接受标志、合法动作掩码、随机数、双方状态、回合数、阶段、胜方与房主，再开始计时。18 组动作序列合计 728,064 个联合步，含 83,278 个补位步。计时重放相同序列，不增加独立样本数。

**两项的区别**　连续推进组每步刷新掩码，JAX 在设备内循环，窗末同步。观测组每步同步并生成两席各自可见的 11 组张量，按 `seen` 规则隐藏未展示的信息。原生单线程与 GPU 逐步核对的整数和掩码完全一致，浮点最大绝对误差约为 `9.54e-7`，通过相对容差 `2e-7` 与绝对容差 `1e-7` 的联合检查。计时均排除开局、恢复初态、动作生成、跨设备回读核验、策略和学习。

**统计**　每个种子和配置预热 2 窗，计时 9 窗。各系统按随机顺序交错运行，合并 27 个窗口的总步数和总耗时。各组计时短，尤其是小批量的 CPU 数据，容易受调度影响。训练组的动作由策略实时产生，初态和同步方式也有差异，不能用两表相减估计某个模块的耗时。

[分项 CSV](throughput.csv) 中 `simulation` 为连续推进，`views` 为逐步生成观测。`input_sha256` 标识输入，`distinct_leads` 为首发物种数，`replacements` 为每窗补位步数。`max_view_error` 是同一输入下单线程与 GPU 的最大观测误差。末 9 列为独立计时窗口的纳秒数。

## English

JAX PPO · RTX 5060 Ti · i5-12600KF · Joint steps/s including policy updates

| Test | Result | Data |
| --- | --- | --- |
| 6v6 · Full catalog | OpenSeer led at 128, 1,024 and 4,096 battles. At 8,192, SeerJAX reached 280,783 steps/s vs. 216,735 for OpenSeer on 16 threads. | [Timings](training.csv) |
| 6v6 · 27 species | SeerCUDA led at 128 and 1,024 battles. SeerJAX led at 4,096 and 8,192. | [Timings](six.csv) |
| 1v1 · Fixed opponent | Final scores differed by less than 0.02 percentage points. All paired 95% bootstrap intervals for median throughput ratios included 1. | [Training and scores](duel.csv) |
| 6v6 · Round robin | Belief-PPO + GNN led 45 policies with a score of 90.36%. Training budgets varied. | [Standings](rankings.csv) |

<details>
<summary>Timing and scoring</summary>

Both 6v6 tests used three seeds and five timed windows per seed after two warm-up windows. Each window included 64 steps per battle and two full-batch PPO updates. Timing covers observations, transfers or layout conversion, inference, battle resolution, resets and advantage estimation. It excludes drafting, compilation and warm-up.

- **Full catalog** · OpenSeer 1.3.16 and SeerJAX reset to prebuilt openings. Actions and terminal flags matched across 12,902,400 steps per system. Peak rates differed by 10% at different batch sizes.
- **27-species subset** · Teams were resampled after each game from 134 builds with 142 moves. SeerCUDA compiles the rule graph to device functions. SeerTriton interprets it on the GPU.
- **1v1** · Each of six seeds ran 64 rounds of 512 duels × 64 steps. All synchronized wall times count, including the last JAX run with an XLA timer warning.
- **Standings** · Each policy played 44 opponents on both sides of 64 seeds, for 5,632 games. Scores count a win as one point and a draw as half a point.
- **[Step latency](#受限-6v6-单步延迟)** · Each 1,024-game batch had 32 or 1,024 switches and 32 automatic moves. Timing includes action validation and one transition on the 27-species subset.

</details>

[Port validation](fidelity.md#english) · [6v6 simulation](throughput.csv) · [1v1 simulation](scaling.md#english-summary) · [Historical results](historical.md#english-summary)
