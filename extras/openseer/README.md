# 固定 6v6 的 CUDA C++ 和 Triton 内核

本例用 32 局独立的离线对战演示一次联合动作。两队各六只，使用自定义面板、一个攻击技能和开局 10 点护盾。每四局依次演示双方攻击、甲方换人、乙方换人和双方换人。无需下载图鉴或规则快照。

**适用范围**仅限可由 [lower.py](lower.py) 展开的 OpenSeer 规则子集。这个示例跳过组队和禁选，关闭药剂。编译器拒绝完整图鉴的打包规则程序，遇到未支持的 JAX 算子也会停止。主引擎始终使用 JAX CUDA。

## 运行

在 Linux 或 WSL2 上使用 NVIDIA GPU，从仓库根目录运行。先按照[环境说明](../README.md#环境)准备两个独立的 Python 环境。

- `UV_PROJECT_ENVIRONMENT` 指向本项目的 Python 3.12 环境。已验证 JAX 0.12.2 和 CUDA 13。CUDA C++ 编译还需要系统的 `g++`，以及该环境中 `nvidia/cu13/bin/nvcc` 与 `libcudart.so.13`。
- `GPU_PYTHON` 指向另一个环境的 Python 可执行文件。已验证 Python 3.11、PyTorch 2.7.1+cu128、Triton 3.3.1 和 NumPy。此进程只用 PyTorch 管理 CUDA 张量和流。

先设置这两个变量的绝对路径。将编译产物和数组保存在仓库外的空目录。**只运行由你本地生成并信任的程序**，执行时会编译和加载代码。

```bash
: "${UV_PROJECT_ENVIRONMENT:?Set the JAX environment directory}"
: "${GPU_PYTHON:?Set the Python executable for PyTorch CUDA and Triton}"
export JAX_PLATFORMS=cuda
export TMPDIR="${TMPDIR:-$HOME/workspace/scratch}"
mkdir -p "$TMPDIR"
OUT=$(mktemp -d "$TMPDIR/seerjax-6v6.XXXXXXXX")
"$UV_PROJECT_ENVIRONMENT/bin/python" -m extras.openseer.prepare "$OUT"
"$GPU_PYTHON" -m extras.openseer.run "$OUT" --backend cuda
"$GPU_PYTHON" -m extras.openseer.run "$OUT" --backend triton
```

最后两条命令可任选其一。运行成功时，前四局的出战槽位为 `[[0, 0], [1, 0], [0, 1], [1, 1]]`。

## 文件与执行方式

1. [prepare.py](prepare.py) 在 JAX CUDA 上初始化对局，追踪单局规则图，将其转换为带类型的标量指令。输出 `program.json`、`inputs.npy` 和输出字段布局 `fields.json`。
2. [cuda.py](cuda.py) 生成 CUDA C++ 并编译为共享库，每个线程推进一局。[triton_backend.py](triton_backend.py) 在 GPU 上解释指令表，每个 warp 推进 32 局。两个内核都保留换人分支。
3. [run.py](run.py) 执行一次，检查每局均完成一个合法回合，将完整结果写入 `cuda.npy` 或 `triton.npy`。数组形状为 `[标量字段数, 32]`。每项用 int64 存放原始位，32 位字段需取低 32 位再按原类型解释。

## English

Run the commands above from the repository root. Point `UV_PROJECT_ENVIRONMENT` at the JAX CUDA 13 environment and `GPU_PYTHON` at a separate Python executable with CUDA-enabled PyTorch, Triton and NumPy. Use a fresh, trusted working directory outside the repository. Run either backend after preparation.

Each kernel advances one turn in 32 independent, fixed 6v6 battles. The small custom rule book requires no external assets. The compiler supports a subset of OpenSeer rules and cannot lower the packed full-catalog kernel.
