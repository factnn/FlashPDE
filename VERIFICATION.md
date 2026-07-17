# Gradient Verification Results

Each FlashPDE operator is compared with its eager PyTorch finite-difference
reference on identical deterministic float64 fields. The check differentiates
the scalar residual loss with respect to every physical input field.

- Generated: 2026-07-17T08:06:51.615278+00:00
- Device: NVIDIA A100-SXM4-40GB
- PyTorch: 2.9.1+cu128
- Triton: 3.5.1
- Seed: 42
- Pass rule: grad_abs <= 1e-08 or grad_rel <= 1e-07

| Operator | Case | Grid | Loss abs. | Grad abs. | Ref. grad inf. | Grad rel. | Status |
|---|---|---:|---:|---:|---:|---:|:---:|
| `1d_steady` | `burgers_1d_steady` | 64 | 1.819e-12 | 2.274e-13 | 9.414e+02 | 2.415e-16 | PASS |
| `1d_unsteady` | `burgers_1d_unsteady` | 8x32 | 0.000e+00 | 1.461e-08 | 1.232e+01 | 1.186e-09 | PASS |
| `1d_heat` | `diffusion_1d` | 8x32 | 0.000e+00 | 6.821e-13 | 2.816e+03 | 2.422e-16 | PASS |
| `2d_compressible` | `sod_1d` | 8x32 | 2.091e-07 | 3.479e-08 | 4.456e+02 | 7.808e-11 | PASS |
| `2d_poisson` | `poisson_2d` | 16 | 0.000e+00 | 3.638e-12 | 3.061e+04 | 1.188e-16 | PASS |
| `2d_transport` | `transport_2d` | 6x12 | 0.000e+00 | 3.356e-09 | 2.989e-01 | 1.123e-08 | PASS |
| `2d_wave` | `wave_2d` | 6x12 | 4.547e-13 | 1.168e-06 | 4.137e+01 | 2.822e-08 | PASS |
| `2d_allencahn` | `allen_cahn` | 8x32 | 7.105e-15 | 6.044e-08 | 7.013e+00 | 8.618e-09 | PASS |
| `2d_ns_steady` | `ldc_2d` | 16 | 0.000e+00 | 7.105e-15 | 4.615e+01 | 1.540e-16 | PASS |
| `2d_ns_unsteady` | `tgv_2d` | 6x12 | 0.000e+00 | 2.647e-09 | 3.713e-01 | 7.130e-09 | PASS |
| `3d_ns_steady` | `ldc_3d` | 8 | 1.705e-13 | 8.504e-08 | 1.214e+01 | 7.003e-09 | PASS |
| `3d_ns_unsteady` | `tgv_3d` | 5x8 | 0.000e+00 | 5.365e-09 | 1.930e-01 | 2.780e-08 | PASS |
| `3d_poisson` | `poisson_3d` | 8 | 0.000e+00 | 1.364e-12 | 3.383e+03 | 4.033e-16 | PASS |
| `3d_heat` | `heat_3d` | 5x8 | 0.000e+00 | 4.460e-10 | 1.187e-01 | 3.758e-09 | PASS |

Regenerate with:

```bash
python verify_gradients.py --gpu 0
```

These checks establish implementation agreement for the same discrete operators;
they do not measure discretization accuracy or trained-solution accuracy.
