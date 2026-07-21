# FlashPDE

[English](README.md)

FlashPDE 是一个集成于 PyTorch 的 Triton PDE 融合算子库，面向规则网格上的科学机器学习任务。项目提供 14 个手工推导反向传播的可微算子，覆盖 17 个 1D--3D PDE 测试配置。每个算子均通过 `torch.autograd.Function` 接入 PyTorch，因此可以在不修改神经网络结构和优化器的情况下替换 eager PyTorch 有限差分残差计算。

## 主要特点

- 14 个融合 PDE 算子，覆盖 17 个可运行测试配置；
- Triton 实现前向 stencil、离散伴随反向传播和边界梯度修正；
- 在同一 PyTorch 工作流中支持 MLP 和兼容的 CNN 场生成器；
- 提供 eager PyTorch FD、模型编译和坐标自动微分基线；
- 提供梯度验证、吞吐、固定 epoch、T2S、显存和 kernel scaling 实验入口。

## 安装

FlashPDE 需要 NVIDIA GPU。论文复现环境为 Python 3.10、PyTorch 2.9.1 和 Triton 3.5.1。

### 使用论文复现环境

```bash
git clone https://github.com/factnn/FlashPDE.git
cd FlashPDE
conda env create -f environment.yml
conda activate flashpde
```

### 在已有 PyTorch 环境中安装

请先安装与本机 CUDA 匹配的 PyTorch，然后执行：

```bash
git clone https://github.com/factnn/FlashPDE.git
cd FlashPDE
pip install -e .
```

安装后可使用：

```bash
flashpde-run --help
flashpde-verify --help
```

## 算子与测试配置

离散残差结构相同的测试配置可以复用同一个算子。

| Operator ID | 代表方程 | 测试配置 |
|---|---|---|
| `1d_steady` | 稳态 Burgers | `burgers_1d_steady` |
| `1d_unsteady` | 非稳态 Burgers | `burgers_1d_unsteady` |
| `1d_heat` | 1D 热/扩散方程 | `diffusion_1d` |
| `2d_compressible` | 可压缩 Euler | `sod_1d` |
| `2d_poisson` | 2D Poisson | `poisson_2d` |
| `2d_transport` | 对流--扩散 | `transport_2d`、`diffusion_2d`、`heat_2d` |
| `2d_wave` | 2D 波动方程 | `wave_2d` |
| `2d_allencahn` | Allen--Cahn | `allen_cahn` |
| `2d_ns_steady` | 稳态 Navier--Stokes | `ldc_2d` |
| `2d_ns_unsteady` | 非稳态 Navier--Stokes | `tgv_2d` |
| `3d_ns_steady` | 稳态 Navier--Stokes | `ldc_3d` |
| `3d_ns_unsteady` | 非稳态 Navier--Stokes | `tgv_3d`、`tgv_3d_smooth` |
| `3d_poisson` | 3D Poisson | `poisson_3d` |
| `3d_heat` | 3D 热方程 | `heat_3d` |

## 快速开始

```python
from cases.ldc_2d.physics import loss_triton, make_context, make_mlp

ctx = make_context("cuda")
model = make_mlp().cuda()
loss = loss_triton(model, ctx)
loss.backward()
```

常用 MLP backend 包括 `mlp_vanilla`、`mlp_canpinn`、`mlp_compile` 和 `mlp_triton`。兼容的 case 还提供 CNN backend。完整选项见：

```bash
python run.py --help
```

## 实验复现

以下命令均在仓库根目录运行，通过 `--gpu N` 选择 GPU。

### 14 个算子的梯度验证

```bash
python verify_gradients.py --gpu 0
```

该命令使用 float64 对比 Triton 与 eager PyTorch FD，并重新生成：

- `VERIFICATION.md`：便于人工阅读的结果表；
- `verification_results.json`：机器可读结果。

仓库提交的[梯度验证报告](VERIFICATION.md)记录了 A100 上 14/14 算子通过验证。

### 前向--反向吞吐

```bash
python run.py --case ldc_2d --backend all --track 1 --gpu 0
```

Track 1 先执行 warm-up，再重复计时，报告延迟、吞吐和 PyTorch 峰值分配显存。计时区间包含网络前向、PDE 残差、损失和反向传播，但不包含优化器更新。

### 固定 epoch 训练

```bash
python run.py \
  --case ldc_2d \
  --backend mlp_canpinn,mlp_triton \
  --track 2 \
  --max-epochs 10000 \
  --gpu 0
```

### Time to Solution（T2S）

每个 case 在 `physics.py` 中定义默认阈值。五个 seed 的对比可运行：

```bash
python run.py \
  --case ldc_2d \
  --backend mlp_canpinn,mlp_triton \
  --track 2 \
  --runs 5 \
  --max-epochs 300000 \
  --gpu 0
```

使用 `--threshold VALUE` 可覆盖默认阈值。Track 2 默认将历史、checkpoint、统计和图片写入 `output/<case>/`，也可通过 `--out-dir` 修改。

### Kernel scaling

```bash
python scaling.py --case ldc_2d --gpu 0
```

Scaling 不运行神经网络，而是在随机物理场上比较 PyTorch FD 与 Triton。输出保存至 `output/scaling/scaling_<case>.npy`。各 case 的网格序列定义在 `scaling.py` 的 `SCALING_GRIDS` 中。

### 遍历全部 17 个 case

```bash
python run.py --case all --backend mlp_canpinn,mlp_triton --track 1 --gpu 0
```

完整收敛实验耗时较长，建议逐 case 运行，或使用仓库中的多 GPU 脚本。

## 目录结构

```text
cases/                 PDE、模型、阈值和误差指标
kernels/               14 个 Triton 算子
engine/                吞吐和收敛实验引擎
plots/                 物理解和收敛结果绘图
solvers/               部分 case 使用的数值参考解
verify_gradients.py    统一 float64 算子验证
scaling.py             kernel-only scaling
run.py                 统一实验入口
```

## 结果

- [梯度验证](VERIFICATION.md)
- [Benchmark 汇总](BENCHMARK.md)

性能取决于 GPU、软件版本、网格形状以及 Triton 首次 autotuning。首次编译开销不应与 steady-state throughput 混为一谈。

## 适用范围与限制

FlashPDE 当前面向规则笛卡尔网格和 Triton 支持的 NVIDIA GPU。增加新的 PDE 残差需要推导相应离散伴随并实现算子。FlashPDE 只加速 PDE 计算；当神经网络计算占主导时，端到端收益会较小。

## 引用

如果使用 FlashPDE，请引用我们的论文（[arXiv:2607.18020](https://arxiv.org/abs/2607.18020)）：

```bibtex
@misc{zang2026flashpde,
  title         = {{FlashPDE: A Drop-in Fused Triton Operator Library for Neural PDE Solvers}},
  author        = {Peiyu Zang and Bosen Xie and Ruoxiang Xu and Yongqiang Cai},
  year          = {2026},
  eprint        = {2607.18020},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2607.18020}
}
```

GitHub 也会读取 [`CITATION.cff`](CITATION.cff) 生成引用信息。

## 许可证

FlashPDE 使用 [MIT License](LICENSE)。
