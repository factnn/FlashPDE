"""
2D Wave Equation Triton kernels: Forward + Adjoint Backward.
PDE: u_tt = c²*(u_xx + u_yy)
One scalar field U: [Nt, Nx, Ny]. Wave speed c.
"""
import torch
import triton
import triton.language as tl


# ── Forward kernel ─────────────────────────────────────────────────────────
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_X': 8, 'BLOCK_Y': 8}),
        triton.Config({'BLOCK_X': 16, 'BLOCK_Y': 16}),
        triton.Config({'BLOCK_X': 32, 'BLOCK_Y': 32}),
        triton.Config({'BLOCK_X': 16, 'BLOCK_Y': 32}),
    ],
    key=['Nx', 'Ny'],
)
@triton.jit
def wave2d_fwd_kernel(
    U_ptr, res_ptr,
    Nt: tl.constexpr, Nx: tl.constexpr, Ny: tl.constexpr,
    dx: tl.constexpr, dy: tl.constexpr, dt: tl.constexpr,
    c: tl.constexpr,
    BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr,
):
    """Each program handles BLOCK_X x BLOCK_Y interior points at one t-slice."""
    pid_t = tl.program_id(0)
    pid_x = tl.program_id(1)
    pid_y = tl.program_id(2)
    it = pid_t + 1
    ix = pid_x * BLOCK_X + tl.arange(0, BLOCK_X)[:, None] + 1
    iy = pid_y * BLOCK_Y + tl.arange(0, BLOCK_Y)[None, :] + 1
    mask = (ix < Nx - 1) & (iy < Ny - 1)

    st = Nx * Ny; sx = Ny
    base = it * st + ix * sx + iy

    u_c  = tl.load(U_ptr + base,        mask=mask)
    u_xp = tl.load(U_ptr + base + sx,   mask=mask)
    u_xm = tl.load(U_ptr + base - sx,   mask=mask)
    u_yp = tl.load(U_ptr + base + 1,    mask=mask)
    u_ym = tl.load(U_ptr + base - 1,    mask=mask)
    u_tp = tl.load(U_ptr + base + st,   mask=mask)
    u_tm = tl.load(U_ptr + base - st,   mask=mask)

    # Second-order time derivative (central difference)
    u_tt = (u_tp - 2.0*u_c + u_tm) / (dt*dt)
    u_xx = (u_xp - 2.0*u_c + u_xm) / (dx*dx)
    u_yy = (u_yp - 2.0*u_c + u_ym) / (dy*dy)

    res = u_tt - c*c*(u_xx + u_yy)

    ot = pid_t
    ox = pid_x * BLOCK_X + tl.arange(0, BLOCK_X)[:, None]
    oy = pid_y * BLOCK_Y + tl.arange(0, BLOCK_Y)[None, :]
    omask = (ox < Nx - 2) & (oy < Ny - 2)
    osx = Ny - 2
    oidx = ot * (Nx - 2) * (Ny - 2) + ox * osx + oy

    tl.store(res_ptr + oidx, res, mask=omask)


# ── Backward (adjoint) kernel ──────────────────────────────────────────────
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_X': 8, 'BLOCK_Y': 8}),
        triton.Config({'BLOCK_X': 16, 'BLOCK_Y': 16}),
        triton.Config({'BLOCK_X': 32, 'BLOCK_Y': 32}),
        triton.Config({'BLOCK_X': 16, 'BLOCK_Y': 32}),
    ],
    key=['Nx', 'Ny'],
)
@triton.jit
def wave2d_bwd_kernel(
    G_ptr, grad_ptr,
    Nt: tl.constexpr, Nx: tl.constexpr, Ny: tl.constexpr,
    dx: tl.constexpr, dy: tl.constexpr, dt: tl.constexpr,
    c: tl.constexpr,
    BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr,
):
    """
    Adjoint of wave equation stencil.
    For each interior point, accumulate contributions from all residuals.
    """
    pid_t = tl.program_id(0)
    pid_x = tl.program_id(1)
    pid_y = tl.program_id(2)
    it = pid_t + 1
    ix = pid_x * BLOCK_X + tl.arange(0, BLOCK_X)[:, None] + 1
    iy = pid_y * BLOCK_Y + tl.arange(0, BLOCK_Y)[None, :] + 1
    mask = (ix < Nx - 1) & (iy < Ny - 1)

    gt = it - 1; gx = ix - 1; gy = iy - 1
    gsx = Ny - 2
    bg = gt * (Nx - 2) * (Ny - 2) + gx * gsx + gy

    m_tp = (gt + 1 < Nt - 2) & mask
    m_tm = (gt - 1 >= 0) & mask
    m_xp = (gx + 1 < Nx - 2) & mask
    m_xm = (gx - 1 >= 0) & mask
    m_yp = (gy + 1 < Ny - 2) & mask
    m_ym = (gy - 1 >= 0) & mask

    g_c  = tl.load(G_ptr + bg, mask=mask, other=0.0)
    g_tp = tl.load(G_ptr + bg + (Nx-2)*gsx, mask=m_tp, other=0.0)
    g_tm = tl.load(G_ptr + bg - (Nx-2)*gsx, mask=m_tm, other=0.0)
    g_xp = tl.load(G_ptr + bg + gsx, mask=m_xp, other=0.0)
    g_xm = tl.load(G_ptr + bg - gsx, mask=m_xm, other=0.0)
    g_yp = tl.load(G_ptr + bg + 1, mask=m_yp, other=0.0)
    g_ym = tl.load(G_ptr + bg - 1, mask=m_ym, other=0.0)

    idt2 = 1.0 / (dt*dt)
    idx2 = 1.0 / (dx*dx)
    idy2 = 1.0 / (dy*dy)
    c2 = c*c

    # Adjoint of wave equation (linear, symmetric stencil)
    grad_u = g_c * (-2.0*idt2 + 2.0*c2*(idx2 + idy2))  # center coeff
    grad_u += (g_tm + g_tp) * idt2                     # time neighbors
    grad_u -= c2 * (g_xm + g_xp) * idx2                # x neighbors
    grad_u -= c2 * (g_ym + g_yp) * idy2                # y neighbors

    st = Nx * Ny; sx = Ny
    base = it * st + ix * sx + iy
    tl.store(grad_ptr + base, grad_u, mask=mask)


class _Wave2DTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, U, dx, dy, dt, c_val):
        U = U.contiguous()
        Nt, Nx, Ny = U.shape
        N_total = (Nt - 2) * (Nx - 2) * (Ny - 2)

        res = torch.empty(N_total, device=U.device, dtype=U.dtype)
        grid = lambda meta: (
            Nt - 2,
            (Nx - 2 + meta['BLOCK_X'] - 1) // meta['BLOCK_X'],
            (Ny - 2 + meta['BLOCK_Y'] - 1) // meta['BLOCK_Y'],
        )
        wave2d_fwd_kernel[grid](U, res, Nt, Nx, Ny, dx, dy, dt, c_val)

        ctx.res = res
        ctx.dx, ctx.dy, ctx.dt, ctx.c_val = dx, dy, dt, c_val
        ctx.shape = (Nt, Nx, Ny)
        return (res**2).mean()

    @staticmethod
    def backward(ctx, grad_out):
        Nt, Nx, Ny = ctx.shape
        res = ctx.res
        dx, dy, dt, c_val = ctx.dx, ctx.dy, ctx.dt, ctx.c_val
        N_total = res.numel()

        scale = (2.0 / N_total) * grad_out
        G = res * scale

        grad_u = torch.zeros(Nt, Nx, Ny, device=res.device, dtype=res.dtype)
        grid = lambda meta: (
            Nt - 2,
            (Nx - 2 + meta['BLOCK_X'] - 1) // meta['BLOCK_X'],
            (Ny - 2 + meta['BLOCK_Y'] - 1) // meta['BLOCK_Y'],
        )
        wave2d_bwd_kernel[grid](G, grad_u, Nt, Nx, Ny, dx, dy, dt, c_val)

        # Boundary contributions
        G_3d = G.reshape(Nt - 2, Nx - 2, Ny - 2)
        idt2 = 1.0 / (dt*dt)
        idx2 = 1.0 / (dx*dx)
        idy2 = 1.0 / (dy*dy)
        c2 = c_val*c_val

        # Time boundaries
        grad_u[0, 1:-1, 1:-1] += G_3d[0] * idt2
        grad_u[Nt-1, 1:-1, 1:-1] += G_3d[-1] * idt2
        # X boundaries
        grad_u[1:-1, 0, 1:-1] += -G_3d[:, 0, :] * c2 * idx2
        grad_u[1:-1, Nx-1, 1:-1] += -G_3d[:, -1, :] * c2 * idx2
        # Y boundaries
        grad_u[1:-1, 1:-1, 0] += -G_3d[:, :, 0] * c2 * idy2
        grad_u[1:-1, 1:-1, Ny-1] += -G_3d[:, :, -1] * c2 * idy2

        return grad_u, None, None, None, None


def wave2d_residual_triton(U, dx, dy, dt, c_val):
    return _Wave2DTriton.apply(U.contiguous(), dx, dy, dt, c_val)


if __name__ == "__main__":
    import numpy as np
    device = "cuda"
    dtype = torch.float64
    Nt, Nx, Ny = 20, 64, 64
    c_val = 1.0
    dx = 2.0 * np.pi / Nx
    dy = 2.0 * np.pi / Ny
    dt = 1.0 / (Nt - 1)

    x = torch.arange(Nx, device=device, dtype=dtype) * dx
    y = torch.arange(Ny, device=device, dtype=dtype) * dy
    t = torch.linspace(0, 1, Nt, device=device, dtype=dtype)
    T, X, Y = torch.meshgrid(t, x, y, indexing='ij')

    # Exact: u = cos(ωt)*sin(kx)*sin(ky), ω² = c²(kx² + ky²)
    kx, ky = 1.0, 1.0
    omega = c_val * np.sqrt(kx**2 + ky**2)
    U_exact = torch.cos(omega * T) * torch.sin(kx * X) * torch.sin(ky * Y)

    # PyTorch FD
    def pde_pt(U, dx, dy, dt):
        u_tt = (U[2:, 1:-1, 1:-1] - 2*U[1:-1, 1:-1, 1:-1] + U[:-2, 1:-1, 1:-1]) / (dt*dt)
        u_xx = (U[1:-1, 2:, 1:-1] - 2*U[1:-1, 1:-1, 1:-1] + U[1:-1, :-2, 1:-1]) / (dx*dx)
        u_yy = (U[1:-1, 1:-1, 2:] - 2*U[1:-1, 1:-1, 1:-1] + U[1:-1, 1:-1, :-2]) / (dy*dy)
        res = u_tt - c_val**2 * (u_xx + u_yy)
        return (res**2).mean()

    U1 = U_exact.clone().requires_grad_(True)
    U2 = U_exact.clone().requires_grad_(True)
    loss_pt = pde_pt(U1, dx, dy, dt)
    loss_tr = wave2d_residual_triton(U2, dx, dy, dt, c_val)
    print(f"Forward rel_err: {abs(loss_pt.item()-loss_tr.item())/(abs(loss_pt.item())+1e-12):.2e}")

    loss_pt.backward(); loss_tr.backward()
    err = (U1.grad - U2.grad).abs().max().item()
    print(f"Grad max err: {err:.2e}")
    print(f"{'PASS' if err < 1e-8 else 'FAIL'}")
