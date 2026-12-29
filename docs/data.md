# 离线对战数据

固定阵容的 **2v2** 使用仓库自带的 [规则表](../config/pvp-2v2.json)，无需下载数据。6v6 按所选引擎准备一套数据即可。

| 6v6 引擎 | 使用的数据 | 首次准备 |
| --- | --- | --- |
| `rules.NATIVE`（默认）和 `rules.OPENSEER_CORE` | 本项目配置的精灵池、技能和魂印 | [原生快照](#原生快照) |
| `rules.OPENSEER` | OpenSeer 1.3.16 的完整图鉴、装备和规则图 | [完整图鉴](#完整图鉴) |

在仓库根目录使用已激活的 Python 3.12 环境。先将 `SEER_JAX_DATA` 设为仓库外的数据目录，再启动 Python。下面的命令使用 Bash。

```bash
export JAX_PLATFORMS=cuda
export SEER_JAX_DATA="${SEER_JAX_DATA:-$HOME/workspace/data/seer-jax}"
```

引擎只读本地文件。更新快照前，建议给 `SEER_JAX_DATA` 指定新目录，保留上一套可用数据。切换目录或更新快照后需重启 Python 进程。

## 原生快照

如果已有匹配的快照，按下表放置后直接校验。技能和公开规则的三个文件名由 [effects.lock.json](../config/effects.lock.json) 中的摘要决定，技能快照中另有图鉴摘要。

| 相对 `SEER_JAX_DATA` 的路径 | 内容 |
| --- | --- |
| `catalog/<图鉴摘要>.json` | 精灵图鉴，文件名中的 SHA-256 对应技能快照的 `catalog` 字段 |
| `catalog/latest.json` | 指向上述图鉴的相对符号链接，或其逐字节副本 |
| `effects/<sha256>.json` | 精灵、技能和魂印绑定及效果参数 |
| `public-rules/<public_sha256>.json` | 技能、属性、克制关系和参数宽度 |
| `public-rules/<souls_sha256>.json` | 魂印归属及版本信息 |

也可按顺序从 SeerAPI 获取当前公开图鉴和规则。以下四条命令需要联网。第一条更新 `catalog/latest.json`，其余命令分别输出三个摘要，保留仓库中的版本锁。生成技能快照需要 CUDA。

```bash
python -m seerjax.data.catalog
python -m seerjax.data.effect_catalog --sync
python -m seerjax.data.public_rules --sync
python -m seerjax.data.public_rules --sync-souls
```

**当前下载结果可能与锁定版本不同。** 如果摘要不匹配，需取得与版本锁一致的历史快照。仅重命名文件会导致校验失败。主动迁移到新数据版本时，应在自己的工作副本中复核技能、魂印、配装和规则变化，再一起更新对应的锁文件与配置。

以下检查使用本地快照。加载场景会核对三份快照的摘要、图鉴版本及配装绑定，并在 GPU 上构建场景。默认 `ranked` 模式要求图鉴内的限池仍在有效期内。使用历史图鉴时可以明确选择 `unlimited`，该模式不应用赛季限池。

```bash
python - <<'PY'
from seerjax import battle, pvp_6v6, rules

game = battle.load_scenario(
    rules.PVP_6V6, match=pvp_6v6.Match(mode="unlimited"), engine=rules.NATIVE
)
print(game.metadata["engine"], game.size, game.action_count)
PY
```

## 完整图鉴

使用 [OpenSeer 1.3.16 固定提交](https://github.com/hmty-CHEN/OpenSeer/tree/9417bbcae01e0ecd09f126341796a0c12c3705bf) 的本地构建产物。请查看[数据来源说明](../tools/openseer/NOTICE)和[上游许可](../tools/openseer/LICENSE.OpenSeer)。仓库未附带外部数据或构建产物。

已有匹配的快照时，将以下文件放在 `$SEER_JAX_DATA/openseer-9417bbca/`，直接执行本节最后的校验。

- 图鉴及装备包含 `manifest.json`、`roster.json`、`gear.json`、`ir.json`、`pvp_pools.json` 和 `tables.json`。
- 观测计数定义保存在 `counters.json`。
- 规则程序包含 `graph.json`、`nodes.u32`、`branches.u32`、`targets.u32` 和 `constants.u32`。

### 从上游构建产物生成快照

按上游说明完成该版本的数据生成。设置 `ENGINE` 指向上游 `engine/` 目录，`POOLS` 指向同版本的 `data/meta/pvp_pools.json`。需要完整的 `$ENGINE/src/` 和 `$ENGINE/gen/`，其中生成目录应包含 `data.inc`、`ir.inc`、`roster.json`、`gear.json` 和 `ir.json`。

在已有项目环境中安装可选构建依赖。使用 uv 时，先设置 `UV_PROJECT_ENVIRONMENT` 指向仓库外的项目环境。以下步骤只读取上游文件，临时模块保存在工作目录，最终快照写入数据目录。

```bash
(
    set -eu
    : "${UV_PROJECT_ENVIRONMENT:?请指定已有项目环境的绝对路径}"
    : "${ENGINE:?请指定上游 engine 目录}"
    : "${POOLS:?请指定上游 pvp_pools.json 文件}"
    uv sync --locked --inexact --group openseer-port
    source "$UV_PROJECT_ENVIRONMENT/bin/activate"
    export TMPDIR="${TMPDIR:-$HOME/workspace/scratch}"
    mkdir -p "$TMPDIR"
    work=$(mktemp -d "$TMPDIR/seerjax-catalog.XXXXXXXX")
    python -m tools.openseer.counters \
        --src "$ENGINE/src" --gen "$ENGINE/gen" --registry "$work/runtime.json"
    python -m seerjax.full.import_catalog \
        --gen "$ENGINE/gen" --pools "$POOLS" --registry "$work/runtime.json"
    python -m tools.openseer.frontend "$ENGINE/src" "$ENGINE/gen" "$work/rules.wasm"
    python -m tools.openseer.lower "$work/rules.wasm"
)
```

构建顺序很重要。计数导出器先生成注册表，图鉴导入器按固定摘要检查五份输出，最后两条命令将规则转换为 GPU 使用的静态表。对战时无需 Zig、Wasmtime 或临时的 WebAssembly 模块。

### 校验完整图鉴

以下命令检查本地固定图鉴、观测计数文件和规则图，加载 6v6 预设场景。规则数组的内容摘要按 `graph.json` 核验。若提示版本或摘要不匹配，请检查所有输入是否来自同一次固定版本构建。

```bash
python - <<'PY'
from seerjax import battle, rules
from seerjax.full import catalog

for name in catalog.FROZEN:
    catalog.read(name)
counts = catalog.read("counters.json")
for key in ("soul", "suit"):
    if not counts[key]:
        raise ValueError(f"Missing counter definitions for {key}")
game = battle.load_scenario(rules.PVP_6V6, engine=rules.OPENSEER)
print(game.metadata["engine"], game.size, game.action_count)
PY
```

## English quick guide

The 2v2 preset is self-contained. Set `SEER_JAX_DATA` outside the checkout before importing SeerJAX. Choose one of the two independent 6v6 data paths above.

- For `NATIVE` and `OPENSEER_CORE`, use local snapshots matching `config/effects.lock.json`. The four optional SeerAPI commands fetch current public data, which may differ from the pinned version. The local check uses `unlimited` to avoid season-specific pool limits.
- For `OPENSEER`, use the complete `openseer-9417bbca/` snapshot or generate it from the pinned upstream build. Set `ENGINE` to the upstream `engine/` directory containing `src/` and `gen/`, and `POOLS` to the matching `data/meta/pvp_pools.json`. Run the build commands in order, then run the final Python check.
