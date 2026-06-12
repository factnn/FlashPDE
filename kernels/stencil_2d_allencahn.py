"""
Allen-Cahn Equation Triton Kernel: u_t = eps*u_xx + u - u^3 + f(x,t).
Manufactured solution: u = exp(-t)*sin(pi*x), with f = u*(eps*pi^2 - 2) + u^3.
Data: U: [Nt, Nx], contiguous row-major. Stencil: 5-point (center + t±1 + x±1).
"""
import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({'BLOCK': 64}),
        triton.Config({'BLOCK': 128}),
        triton.Config({'BLOCK': 256}),
        triton.Config({'BLOCK': 512}),
    ],
    key=['N_total'],
)
@triton.jit
def allencahn_fwd_kernel(
    U_ptr, F_ptr, res_ptr,
    Nt: tl.constexpr, Nx: tl.constexpr,
    dx: tl.constexpr, dt: tl.constexpr, eps: tl.constexpr,
    N_total: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N_total

    Ni_nx = Nx - 2
    it = idx // Ni_nx + 1
    ix = idx % Ni_nx + 1

    stride = Nx
    base = it * stride + ix

    u_c  = tl.load(U_ptr + base, mask=mask)
    u_tp = tl.load(U_ptr + base + stride, mask=mask)
    u_tm = tl.load(U_ptr + base - stride, mask=mask)
    u_xp = tl.load(U_ptr + base + 1, mask=mask)
    u_xm = tl.load(U_ptr + base - 1, mask=mask)
    f_c  = tl.load(F_ptr + base, mask=mask)

    u_t  = (u_tp - u_tm) / (2.0 * dt)
    u_xx = (u_xp - 2.0 * u_c + u_xm) / (dx * dx)
    u3   = u_c * u_c * u_c

    res = u_t - eps * u_xx - u_c + u3 - f_c

    tl.store(res_ptr + idx, res, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({'BLOCK': 64}),
        triton.Config({'BLOCK': 128}),
        triton.Config({'BLOCK': 256}),
        triton.Config({'BLOCK': 512}),
    ],
    key=['N_total'],
)
@triton.jit
def allencahn_bwd_kernel(
    U_ptr, G_ptr, grad_U_ptr,
    Nt: tl.constexpr, Nx: tl.constexpr,
    dx: tl.constexpr, dt: tl.constexpr, eps: tl.constexpr,
    N_total: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N_total

    Ni_nx = Nx - 2
    it = idx // Ni_nx + 1
    ix = idx % Ni_nx + 1

    stride = Nx
    base = it * stride + ix

    # Load center u for reaction derivative (d/du(-u+u^3) = -1+3u^2)
    u_c = tl.load(U_ptr + base, mask=mask)

    # Load gradient at center and neighbors
    bg = idx  # G is flat (Nt-2)*(Nx-2)
    m_tp = (idx + Ni_nx < N_total) & mask
    m_tm = (idx >= Ni_nx) & mask
    m_xp = (ix < Nx - 2) & mask
    m_xm = (ix > 1) & mask

    g_c  = tl.load(G_ptr + bg, mask=mask, other=0.0)
    g_tp = tl.load(G_ptr + bg + Ni_nx, mask=m_tp, other=0.0)
    g_tm = tl.load(G_ptr + bg - Ni_nx, mask=m_tm, other=0.0)
    g_xp = tl.load(G_ptr + bg + 1, mask=m_xp, other=0.0)
    g_xm = tl.load(G_ptr + bg - 1, mask=m_xm, other=0.0)

    idt = 1.0 / (2.0 * dt)
    idx2 = 1.0 / (dx * dx)

    # Adjoint of linear terms (same as heat equation)
    grad_u  = g_c * (2.0 * eps * idx2)   # center Laplacian: -eps*u_xx
    grad_u += (g_tm - g_tp) * idt         # time derivative: u_t
    grad_u -= eps * (g_xp + g_xm) * idx2  # x neighbors

    # Adjoint of reaction terms: d/du(-u + u^3) = -1 + 3*u^2
    reaction_adj = -1.0 + 3.0 * u_c * u_c
    grad_u += g_c * reaction_adj

    tl.store(grad_U_ptr + base, grad_u, mask=mask)


class _AllenCahnTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, U, F, dx, dt, eps_val):
        U = U.contiguous()
        F = F.contiguous()
        Nt, Nx = U.shape
        N_total = (Nt - 2) * (Nx - 2)

        res = torch.empty(N_total, device=U.device, dtype=U.dtype)
        grid = lambda meta: ((N_total + meta['BLOCK'] - 1) // meta['BLOCK'],)
        allencahn_fwd_kernel[grid](U, F, res, Nt, Nx, dx, dt, eps_val, N_total)

        ctx.save_for_backward(U)
        ctx.res = res
        ctx.dx, ctx.dt, ctx.eps_val = dx, dt, eps_val
        ctx.shape = (Nt, Nx)
        return (res**2).mean()

    @staticmethod
    def backward(ctx, grad_out):
        Nt, Nx = ctx.shape
        U, = ctx.saved_tensors
        res = ctx.res
        dx, dt, eps_val = ctx.dx, ctx.dt, ctx.eps_val
        N_total = res.numel()

        scale = (2.0 / N_total) * grad_out
        G = res * scale

        grad_u = torch.zeros(Nt, Nx, device=res.device, dtype=res.dtype)
        grid = lambda meta: ((N_total + meta['BLOCK'] - 1) // meta['BLOCK'],)
        allencahn_bwd_kernel[grid](U, G, grad_u, Nt, Nx, dx, dt, eps_val, N_total)

        idt = 1.0 / (2.0 * dt)
        idx2 = 1.0 / (dx * dx)
        Ni_nx = Nx - 2
        G_2d = G.reshape(Nt - 2, Ni_nx)

        # Time boundaries
        grad_u[0, 1:-1] += -G_2d[0] * idt
        grad_u[Nt-1, 1:-1] += G_2d[-1] * idt

        # X boundaries (only Laplacian contributes, no reaction at boundaries)
        grad_u[1:-1, 0] += -G_2d[:, 0] * eps_val * idx2
        grad_u[1:-1, Nx-1] += -G_2d[:, -1] * eps_val * idx2

        return grad_u, None, None, None, None


def allencahn_residual_triton(U, F, dx, dt, eps_val=0.01):
    return _AllenCahnTriton.apply(U.contiguous(), F.contiguous(), dx, dt, eps_val)


if __name__ == "__main__":
    import numpy as np
    device = "cuda"
    dtype = torch.float64
    Nt, Nx = 100, 256
    eps_val = 0.01
    dx = 2.0 / (Nx - 1)
    dt = 1.0 / (Nt - 1)

    x = torch.linspace(-1, 1, Nx, device=device, dtype=dtype)
    t = torch.linspace(0, 1, Nt, device=device, dtype=dtype)
    T, X = torch.meshgrid(t, x, indexing='ij')

    # Manufactured solution: u = exp(-t) * sin(pi*x)
    U_exact = torch.exp(-T) * torch.sin(np.pi * X)
    pi2 = np.pi ** 2
    U3 = U_exact ** 3
    F = U_exact * (eps_val * pi2 - 2.0) + U3

    # PyTorch FD
    def pde_pt(U, F, dx, dt):
        u_t = (U[2:, 1:-1] - U[:-2, 1:-1]) / (2*dt)
        u_xx = (U[1:-1, 2:] - 2*U[1:-1, 1:-1] + U[1:-1, :-2]) / dx**2
        uc = U[1:-1, 1:-1]
        u3 = uc**3
        fc = F[1:-1, 1:-1]
        res = u_t - eps_val * u_xx - uc + u3 - fc
        return (res**2).mean()

    U1 = U_exact.clone().requires_grad_(True)
    loss_pt = pde_pt(U1, F, dx, dt)
    loss_tr = allencahn_residual_triton(U_exact.clone(), F, dx, dt, eps_val)
    print(f"Forward rel_err: {abs(loss_pt.item()-loss_tr.item())/(abs(loss_pt.item())+1e-12):.2e}")

    U2 = U_exact.clone().requires_grad_(True)
    loss_pt.backward()
    loss_tr2 = allencahn_residual_triton(U2, F, dx, dt, eps_val)
    loss_tr2.backward()
    err = (U1.grad - U2.grad).abs().max().item()
    print(f"Grad max err: {err:.2e}")
    print(f"{'PASS' if err < 1e-5 else 'FAIL'}")
