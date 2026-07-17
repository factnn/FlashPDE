# FlashPDE

A drop-in Triton operator library for accelerating PDE residual computation in physics-informed neural networks (PINNs).

**14 hand-written Triton stencil kernels**, 17 PDE cases, covering 1D-3D, steady-unsteady, 1-4 field PDEs. Packaged as `torch.autograd.Function` — swap one function call, no model changes.

## Quick Start

```python
from cases.ldc_2d.physics import loss_triton, make_context, make_mlp

ctx = make_context("cuda")
model = make_mlp().cuda()
loss = loss_triton(model, ctx)    # <- FlashPDE fused kernel
loss.backward()
```

## Supported PDEs

| Kernel | Dim | Fields | PDE Type |
|--------|-----|--------|----------|
| 1d_steady, 1d_unsteady, 1d_heat | 1D | 1 | Parabolic |
| 2d_poisson, 2d_transport, 2d_wave, 2d_allencahn | 2D | 1 | Various |
| 2d_ns_steady, 2d_ns_unsteady | 2D | 3 | Navier-Stokes |
| 2d_compressible | 2D | 3 | Euler |
| 3d_poisson, 3d_heat | 3D | 1 | Elliptic/Parabolic |
| 3d_ns_steady, 3d_ns_unsteady | 3D | 4 | Navier-Stokes |

## Run Benchmarks

```bash
# Track 0: Kernel-level speedup
python run.py --case ldc_2d --backend mlp_triton,mlp_canpinn --track 0

# Track 1: Per-step throughput
python run.py --case ldc_2d --backend all --track 1

# Track 2: Convergence
python run.py --case ldc_2d --backend mlp_triton,mlp_canpinn --track 2

# Scaling
python scaling.py --case ldc_2d --gpu 0

# Verify all 14 operator gradients against eager PyTorch FD
python verify_gradients.py --gpu 0
```

The committed [verification results](VERIFICATION.md) report float64 forward
and field-gradient discrepancies for one representative case per operator.

## Requirements

- Python 3.10+
- PyTorch 2.x
- Triton 3.x
- NVIDIA GPU (A100 recommended)

## Citation

```bibtex
@software{flashpde2026,
  author       = {{factnn}},
  title        = {FlashPDE: A Drop-in Triton Operator Library for Neural PDE Solvers},
  year         = {2026},
  url          = {https://github.com/factnn/FlashPDE},
  note         = {GitHub repository}
}
```

## License

MIT
