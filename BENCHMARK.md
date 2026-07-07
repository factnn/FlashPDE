# Benchmark Results

All experiments on NVIDIA A100-SXM4-40GB, PyTorch 2.x, Triton 3.x, float32 training.

## Track 0: Kernel-Level Speedup (PDE residual only, no model)

| Case | Grid | PyTorch FD (ms) | FlashPDE (ms) | Speedup |
|------|------|:---:|:---:|:---:|
| burgers_1d_unsteady | 1024×100 | 1.67 | 0.84 | 1.99× |
| diffusion_2d | 64×64×20 | 2.19 | 1.32 | 1.66× |
| ldc_2d | 128×128 | 4.42 | 1.67 | 2.65× |
| tgv_2d | 64×64×20 | 6.53 | 1.96 | 3.33× |
| ldc_3d | 48³ | 11.05 | 3.20 | 3.45× |
| tgv_3d | 32³×10 | 14.27 | 3.33 | 4.28× |

## Track 1: Per-Step Throughput (ms / steps/s)

| Case | vanilla | canpinn | compile | FlashPDE | vs canpinn |
|------|:---:|:---:|:---:|:---:|:---:|
| burgers_1d_unsteady | 10.1/99 | 2.9/350 | 3.1/326 | **2.3/441** | 1.22× |
| diffusion_2d | 31.7/32 | 3.7/271 | 3.8/262 | **3.0/333** | 1.24× |
| ldc_2d | 18.1/55 | 6.5/153 | 6.2/161 | **3.8/260** | 1.70× |
| tgv_2d | 78.5/13 | 7.6/133 | 7.6/132 | **4.3/235** | 1.79× |
| ldc_3d | --- | 11.9/84 | 12.0/82 | **5.2/191** | 2.28× |
| tgv_3d | OOM | 24.4/42 | 20.3/50 | **21.7/45** | 1.12× |

## Track 2: Time-to-Solution (seconds)

| Case | TH | canpinn | FlashPDE | Speedup | FlashPDE L2 |
|------|:--:|:---:|:---:|:---:|------|
| burgers_1d_unsteady | 1e-3 | 223.4 | **178.1** | 1.25× | 0.09% |
| diffusion_2d | 1e-3 | 102.9 | **79.9** | 1.29× | 1.90% |
| ldc_2d | 0.08 | 497.3 | **399.2** | 1.25× | 1.43% |
| tgv_2d | 1e-4 | 1075.8 | **631.3** | 1.70× | 3.30% |
| ldc_3d | 0.42 | 158.9 | **102.5** | 1.55× | 0.015% |
| tgv_3d | 3.5e-3 | 763.0 | **514.5** | 1.48× | 2.93% |

## Scaling (Peak Speedup at Large Grids)

| Case | Max Grid | Points | Peak Speedup |
|------|------|:---:|:---:|
| burgers_1d_unsteady | 1000×2048 | 2M | 5.6× |
| ldc_2d | 4096² | 16.8M | 10.5× |
| tgv_2d | 100×512² | 26.2M | 10.3× |
| ldc_3d | 256³ | 16.8M | 18.1× |
| tgv_3d | 20×128³ | 41.9M | 19.2× |

17 PDE cases total: 6 core cases shown above + 11 additional cases (sod_1d, poisson_2d/3d, heat_2d/3d, wave_2d, allen_cahn, tgv_3d_smooth, transport_2d, burgers_1d_steady, diffusion_1d).
