# Benchmark Results

These are the paper's final reported results on one NVIDIA A100-SXM4-40GB GPU. Training uses float32; gradient verification uses float64. The tables summarize committed results rather than results generated during installation.

## Gradient correctness

All 14 differentiable operators pass the deterministic PyTorch-FD comparison at `rtol=1e-7` and `atol=1e-8`. See [VERIFICATION.md](VERIFICATION.md) for the complete per-operator table and [verification_results.json](verification_results.json) for machine-readable results. Reproduce it with:

```bash
python verify_gradients.py --all --device cuda
```

## Forward-backward latency

Each value is the median of five runs, each with 100 warm-up and 2,900 measured iterations. The timed region includes the neural-network forward pass, PDE residual evaluation, scalar loss, and backward pass; it excludes the optimizer update. `vs canpinn` is `canpinn / FlashPDE`.

| Case | Eager PyTorch FD (ms) | canpinn (ms) | `torch.compile` (ms) | FlashPDE (ms) | vs canpinn |
|---|---:|---:|---:|---:|---:|
| 1D Burgers | 10.11 | 2.85 | 3.06 | **2.34** | 1.22x |
| 2D Diffusion | 31.68 | 3.73 | 3.81 | **3.00** | 1.24x |
| 2D LDC | 18.12 | 6.52 | 6.16 | **3.84** | 1.70x |
| 2D TGV | 78.53 | 7.61 | 7.59 | **4.26** | 1.79x |
| 3D LDC | unavailable (high latency) | 11.93 | 12.01 | **5.24** | 2.28x |
| 3D TGV | OOM | 24.40 | **20.27** | 21.71 | 1.12x |

Run the same protocol with `python run.py --case <case> --track 1 --gpu 0`.

## Time to solution

Time includes optimizer updates, compilation, autotuning, and cold-start overhead. canpinn and FlashPDE are paired over seeds 42--46 and reported as the median together with the standard deviation across seeds; `torch.compile` is a single-seed reference. Runs stop at the prescribed error threshold or 300,000 epochs.

| Case | canpinn (s) | `torch.compile` (s) | FlashPDE (s) | Speedup | Final L2 error, canpinn / FlashPDE |
|---|---:|---:|---:|---:|---:|
| 1D Burgers | 48.5 ± 31.1 | 212.0 | **47.8 ± 29.3** | 1.01x | 0.51% / 0.45% |
| 2D Diffusion | 133.3 ± 11.6 | **94.8** | 109.7 ± 20.5 | 1.22x | 2.02% / 2.07% |
| 2D LDC | 76.9 ± 34.2 | 591.0 | **43.9 ± 10.6** | 1.75x | 4.93% / 4.66% |
| 2D TGV | 1026.0 ± 144.2 | 1136.2 | **696.1 ± 25.6** | 1.47x | 3.24% / 3.27% |
| 3D LDC | 268.4 ± 51.9 | 186.5 | **116.6 ± 29.6** | 2.30x | 0.26% / 0.32% |
| 3D TGV | 866.7 ± 68.5 | **454.0** | 805.0 ± 68.8 | 1.08x | 3.03% / 3.08% |

Run this protocol with `python run.py --case <case> --track 2 --gpu 0`.

## Large-grid scaling

These entries report the largest evaluated grid for five representative cases. Speedup compares the fused operator with eager PyTorch FD residual evaluation.

| Case | Largest evaluated grid | Points | Speedup |
|---|---:|---:|---:|
| 1D Burgers (unsteady) | 1000 × 2048 | 2.0M | 5.6x |
| 2D LDC | 4096² | 16.8M | 10.5x |
| 2D TGV | 100 × 512² | 26.2M | 10.3x |
| 3D LDC | 256³ | 16.8M | 18.1x |
| 3D TGV | 20 × 128³ | 41.9M | **19.2x** |

Re-run a sweep with `python scaling.py --case <case> --gpu 0`.

The repository contains 14 operator implementations covering 17 benchmark configurations. The tables above use the six core cases reported in the paper; the command-line interfaces support the full mapping documented in the README.
