# 独立 CUDA 与 Triton 实现

这里保留两组离线 GPU 实现。它们使用自己的数据布局和调用入口，主包 `seerjax` 不会导入这些模块。完整 OpenSeer 图鉴与规则程序由 [JAX CUDA 移植](../seerjax/full/)执行。

| 实现 | 规则范围 | 入口 |
| --- | --- | --- |
| [固定 1v1](duel/README.md) | 固定阵容和技能，按动作序列推进 23 列状态 | CUDA C++、JAX FFI、Triton |
| [6v6 规则编译](openseer/README.md) | 将受支持的单局 JAX 规则转换成 GPU 程序，示例使用固定的小型规则集 | CUDA C++ 代码生成、Triton 指令执行 |

## 环境

编译与执行使用 NVIDIA GPU。JAX FFI 和规则转换使用[主环境](../README.md)，CUDA 构建需要 g++ 和主环境的 CUDA 13 NVCC。Triton 内核和直接 CUDA 调用使用独立 Python 环境，PyTorch 提供 GPU 张量和流。两个环境分别运行进程。

已验证的独立环境使用 Python 3.11、PyTorch 2.7.1+cu128、Triton 3.3.1 和 NumPy 2.3.5。已有匹配环境时直接设置 `GPU_PYTHON` 指向它的 Python。以下示例仅用于新建独立环境。

```bash
extras_env="$HOME/workspace/envs/venv/seer-jax-extras"
uv venv --python 3.11 "$extras_env"
export GPU_PYTHON="$extras_env/bin/python"
uv pip install --python "$GPU_PYTHON" --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1+cu128
uv pip install --python "$GPU_PYTHON" triton==3.3.1 numpy==2.3.5
```

在仓库根目录运行各子目录的示例。保持 `UV_PROJECT_ENVIRONMENT` 指向 **JAX 环境**。建议将编译缓存和临时文件写到仓库外。

```bash
export TMPDIR="${TMPDIR:-$HOME/workspace/scratch}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$HOME/workspace/.cache/triton}"
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR"
```

只加载自己构建的程序、动态库和缓存。不要把他人提供的中间文件当作可信代码执行。

## English

These optional GPU kernels cover a [fixed 1v1 duel](duel/README.md) and a [subset of 6v6 rule graphs](openseer/README.md). The main JAX engine runs the full catalog separately. Run JAX and the standalone PyTorch/Triton tools in different processes. Keep `UV_PROJECT_ENVIRONMENT` pointed at the JAX CUDA 13 environment and use `GPU_PYTHON` for the separate Python 3.11 interpreter. Only use trusted, locally generated files.
