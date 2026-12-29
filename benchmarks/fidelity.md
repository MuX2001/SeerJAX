# OpenSeer 1.3.16 移植一致性

2026 年 12 月 29 日，SeerJAX 对照 [OpenSeer 1.3.16 固定提交 9417bbca](https://github.com/hmty-CHEN/OpenSeer/tree/9417bbcae01e0ecd09f126341796a0c12c3705bf) 验证了 `rules.OPENSEER` 的完整图鉴与 JAX CUDA 判定。**1,954 场合成对局全部到达终局，36,860 次状态比对均逐字节一致。**

| 范围 | 核对方法与结果 |
| --- | --- |
| 对战 | 种子 7 和 53 各跑一轮，第二轮开启觉醒。1,953 种精灵均担任过首发。覆盖全部 18 个战斗动作编号、8,009 次补位阶段提交和 54 次双方同时主动换人。 |
| 组队与禁选 | 竞技 4 组、狂野 2 组。双方候选数量分别为 23 和 18。共核对 115 步、含初始帧的 121 次观测。阶段、掩码、可见物种、最终配装和开局状态均与上游一致。 |
| 图鉴与配装 | 核对 1,953 种精灵、29 个觉醒形态、20,417 个技能编号和 842 条计数器定义。75,438 次技能槽位判断、1,680 种技能石编码、64,740 条预设配装均一致。另逐件核对 79 套套装、91 个称号与 27 种目镜。 |
| 玩家观测 | 4 种信息可见性配置，共 2,816 份状态、5,632 个玩家视角。整数与掩码完全一致。浮点数最大绝对误差约为 `4.77e-7`，均通过相对容差 `2e-7`、绝对容差 `1e-7` 的联合检查。 |

**状态如何计数**　每次比较 CUDA 和转换前 WebAssembly 构建的 6,928 字节环境状态。总数包含 1,954 次开局、32,900 次接受的联合动作和 2,006 次拒绝的提交，其中 1,954 次专门检查终局后再次提交。另用原生库独立核对接受标志、合法动作、随机数状态、双方状态与回合判定字段。双方同时补位、非法补位、驱逐时换入和掩码外药剂另设 4 个定向用例，均通过，未计入上述场次。

**适用范围**　合成输入覆盖物种与动作编号，未穷举所有技能、效果分支或配装组合。固定版本中，技能引用的 2,316 个正数效果编号有 361 个没有独立注册入口。上述结果仅说明所测样本与该版离线实现的吻合程度，无法推断线上游戏、其他判定版本或独立 GPU 示例的行为。

## English

The December 29, 2026 comparison used the pinned [OpenSeer 1.3.16 revision](https://github.com/hmty-CHEN/OpenSeer/tree/9417bbcae01e0ecd09f126341796a0c12c3705bf) and SeerJAX’s full `rules.OPENSEER` CUDA implementation. **All 1,954 synthetic battles finished. All 36,860 state comparisons matched byte for byte.**

- **Battle state.** Each check compared 6,928 bytes against the WebAssembly build before conversion to GPU rules. The total includes 1,954 openings, 32,900 accepted joint actions and 2,006 rejected submissions, including 1,954 after termination. The native library independently confirmed acceptance, legal masks, RNG, both sides and turn resolution. Two sweeps with seeds 7 and 53 covered all 1,953 species as leads and all 18 action IDs. Four additional cases passed for simultaneous replacement, illegal replacement, forced switching and masked potions.
- **Draft.** Four ranked and two unrestricted drafts matched across 115 steps and 121 observations including initial frames. Final loadouts and opening states also matched.
- **Catalog.** Checks covered 29 awakened forms, 20,417 skill IDs and 842 counter definitions. All 75,438 slot checks, 1,680 stone encodings and 64,740 preset loadouts agreed.
- **Observations.** Four visibility settings yielded 5,632 player views from 2,816 states. Integers and masks matched exactly. The largest absolute float error was `4.77e-7`. All values passed the combined relative and absolute tolerances of `2e-7` and `1e-7`.

The cases do not exhaust skill branches or equipment combinations. Of 2,316 positive effect IDs used by skills, 361 have no separate handler registered in this revision. These results apply only to the sampled offline rules and cannot establish parity with the live game, other rule versions or standalone GPU examples.
