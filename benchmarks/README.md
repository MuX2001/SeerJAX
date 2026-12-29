# OpenSeer 6v6 性能对比

[English](#english) · [训练数据](training.csv) · [引擎分项数据](throughput.csv) · [一致性验证](fidelity.md) · [历史 6v6 对照](historical.md) · [受限 1v1 与多后端](scaling.md)

## 端到端自博弈训练

**在四档实测并行规模中，原版在 128、1,024 和 4,096 路领先。到 8,192 路时，移植版达到 280,783 步/秒，为同批量较快原生配置的 1.30 倍。** 本次用同一套 JAX MLP 和 PPO，比较 [SeerJAX 完整图鉴移植版](https://github.com/MuX2001/SeerJAX/tree/84458a5da25d3a944bfedbb0c1c829f485f88b2a/seerjax/full) 和 [OpenSeer 1.3.16 原生 C++ 对战环境](https://github.com/hmty-CHEN/OpenSeer/tree/9417bbcae01e0ecd09f126341796a0c12c3705bf/engine)。两边都用同一张 GPU 运行策略和优化器。上游独立训练器未参与本次实验。

![完整规则下两种训练流程的吞吐，显示不同并行局数与两档 CPU 线程配置](figures/throughput.svg)

每场对局向前推进一次计一个联合步，双方合计一步，强制补位另计一步。下表单位为**联合步/秒**。末列用两档原生配置中总吞吐较高的一档作分母。数值大于 1 表示 GPU 移植版较快。

| 并行局数 | SeerJAX GPU | 原生 8 线程 | 原生 16 线程 | SeerJAX ÷ 较快原生 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 6,282 | 44,928 | 44,379 | 0.140× |
| 1,024 | 45,793 | 158,670 | 162,367 | 0.282× |
| 4,096 | 166,302 | 243,189 | 255,236 | 0.652× |
| 8,192 | 280,783 | 209,106 | 216,735 | 1.296× |

**同批量与各自最高吞吐**　8,192 路的三个种子下，移植版均领先。原版在本次四档中的最好成绩出现在 4,096 路，16 线程达到 255,236 步/秒。将移植版 8,192 路与原版 4,096 路各自的最高实测吞吐相比，比例为 **1.10×**。这两个批量每次更新使用的样本量不同。四个测量点也无法确定领先方向改变的确切位置。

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

**Native OpenSeer led at 128, 1,024 and 4,096 concurrent battles. At 8,192, the GPU port achieved 280,783 joint steps/s versus 216,735 for the faster native configuration, a 1.30× ratio at that batch size.** Comparing the best measured rates across the four batch sizes yields **1.10×**, with native OpenSeer peaking at 255,236 steps/s at 4,096 battles. The table under *端到端自博弈训练* reports joint battle steps per second, ordered by batch size, SeerJAX GPU, native CPU with 8 threads, native CPU with 16 threads and the GPU rate divided by the higher native rate. Both environments used the same JAX MLP and PPO optimizer on one RTX 5060 Ti with an i5-12600KF under WSL2.

Both paths used OpenSeer 1.3.16 at `9417bbca` with full battle rules. Starting lineups, player sides, random streams and initial parameters were paired. Both seats sampled legal actions during play. Each iteration collected 64 steps per lane and performed two full-batch PPO updates. For each system and seed (42, 7, 97), two warm-up iterations preceded five timed ones. Throughput pools all 15 windows. Each pipeline completed 12,902,400 timed joint steps. Both native configurations matched the port on every sampled action and terminal flag, with zero illegal actions.

Timing includes seat observations, inference, simulation, terminal rewards, resets, advantage estimation and optimization. At 8,192 battles the sample packing operation was compiled before allocating the rollout to reduce peak memory during compilation. The native path includes CPU feature extraction and transfers to and from the GPU. The port keeps the loop on the GPU. Finished lanes cycle through prebuilt 6v6 openings. Team construction, draft, opening generation, compilation, warm-up and validation are excluded. These results measure a particular training setup, with no claim about policy strength or the upstream project's own trainer.

The two engine-only tables replay identical legal actions for eight steps, with and without full two-seat observations. Native multithreaded C++ led at every tested batch size in these two workloads. Their ratios use the GPU as denominator. [Training data](training.csv) · [Engine data](throughput.csv) · [Port validation](fidelity.md#english) · [Historical comparisons](historical.md#english-summary) · [Specialized 1v1](scaling.md#english-summary)
