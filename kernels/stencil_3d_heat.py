"""
3D Heat Equation Triton Kernel: u_t = alpha*(u_xx + u_yy + u_zz)
Data: U: [Nt, Nx, Ny, Nz], contiguous row-major.
Stencil: 7-point spatial + 2-point temporal = 9-point total.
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
def heat3d_fwd_kernel(
    U_ptr, res_ptr,
    Nt: tl.constexpr, Nx: tl.constexpr, Ny: tl.constexpr, Nz: tl.constexpr,
    dx: tl.constexpr, dy: tl.constexpr, dz: tl.constexpr, dt: tl.constexpr,
    alpha: tl.constexpr,
    N_total: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Forward: res = u_t - alpha*(u_xx + u_yy + u_zz) on interior."""
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N_total

    Ni_nx = Nx - 2
    Ni_ny = Ny - 2
    Ni_nz = Nz - 2

    it = idx // (Ni_nx * Ni_ny * Ni_nz) + 1
    rem = idx % (Ni_nx * Ni_ny * Ni_nz)
    ix = rem // (Ni_ny * Ni_nz) + 1
    rem2 = rem % (Ni_ny * Ni_nz)
    iy = rem2 // Ni_nz + 1
    iz = rem2 % Ni_nz + 1

    st = Nx * Ny * Nz    # time stride
    sx = Ny * Nz          # x stride
    sy = Nz               # y stride

    base = it * st + ix * sx + iy * sy + iz

    u_c  = tl.load(U_ptr + base, mask=mask)
    u_tp = tl.load(U_ptr + base + st, mask=mask)
    u_tm = tl.load(U_ptr + base - st, mask=mask)
    u_xp = tl.load(U_ptr + base + sx, mask=mask)
    u_xm = tl.load(U_ptr + base - sx, mask=mask)
    u_yp = tl.load(U_ptr + base + sy, mask=mask)
    u_ym = tl.load(U_ptr + base - sy, mask=mask)
    u_zp = tl.load(U_ptr + base + 1, mask=mask)
    u_zm = tl.load(U_ptr + base - 1, mask=mask)

    u_t  = (u_tp - u_tm) / (2.0 * dt)
    u_xx = (u_xp - 2.0*u_c + u_xm) / (dx*dx)
    u_yy = (u_yp - 2.0*u_c + u_ym) / (dy*dy)
    u_zz = (u_zp - 2.0*u_c + u_zm) / (dz*dz)

    res = u_t - alpha*(u_xx + u_yy + u_zz)

    tl.store(res_ptr + pid * BLOCK + tl.arange(0, BLOCK), res, mask=mask)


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
def heat3d_bwd_kernel(
    G_ptr, grad_U_ptr,
    Nt: tl.constexpr, Nx: tl.constexpr, Ny: tl.constexpr, Nz: tl.constexpr,
    dx: tl.constexpr, dy: tl.constexpr, dz: tl.constexpr, dt: tl.constexpr,
    alpha: tl.constexpr,
    N_total: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Backward: adjoint of 3D heat equation stencil."""
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N_total

    Ni_nx = Nx - 2
    Ni_ny = Ny - 2
    Ni_nz = Nz - 2

    it = idx // (Ni_nx * Ni_ny * Ni_nz) + 1
    rem = idx % (Ni_nx * Ni_ny * Ni_nz)
    ix = rem // (Ni_ny * Ni_nz) + 1
    rem2 = rem % (Ni_ny * Ni_nz)
    iy = rem2 // Ni_nz + 1
    iz = rem2 % Ni_nz + 1

    gt = it - 1; gx = ix - 1; gy = iy - 1; gz = iz - 1
    gstride_x = Ni_ny * Ni_nz
    gstride_t = Ni_nx * Ni_ny * Ni_nz
    bg = gt * gstride_t + gx * gstride_x + gy * Ni_nz + gz

    m_tp = (gt + 1 < Nt - 2) & mask
    m_tm = (gt - 1 >= 0) & mask
    m_xp = (gx + 1 < Ni_nx) & mask
    m_xm = (gx - 1 >= 0) & mask
    m_yp = (gy + 1 < Ni_ny) & mask
    m_ym = (gy - 1 >= 0) & mask
    m_zp = (gz + 1 < Ni_nz) & mask
    m_zm = (gz - 1 >= 0) & mask

    g_c  = tl.load(G_ptr + bg, mask=mask, other=0.0)
    g_tp = tl.load(G_ptr + bg + gstride_t, mask=m_tp, other=0.0)
    g_tm = tl.load(G_ptr + bg - gstride_t, mask=m_tm, other=0.0)
    g_xp = tl.load(G_ptr + bg + gstride_x, mask=m_xp, other=0.0)
    g_xm = tl.load(G_ptr + bg - gstride_x, mask=m_xm, other=0.0)
    g_yp = tl.load(G_ptr + bg + Ni_nz, mask=m_yp, other=0.0)
    g_ym = tl.load(G_ptr + bg - Ni_nz, mask=m_ym, other=0.0)
    g_zp = tl.load(G_ptr + bg + 1, mask=m_zp, other=0.0)
    g_zm = tl.load(G_ptr + bg - 1, mask=m_zm, other=0.0)

    idt = 1.0 / (2.0 * dt)
    idx2 = 1.0 / (dx*dx)
    idy2 = 1.0 / (dy*dy)
    idz2 = 1.0 / (dz*dz)

    # Adjoint of linear heat operator
    grad_u = g_c * (2.0*alpha*(idx2 + idy2 + idz2))   # center: Laplacian
    grad_u += (g_tm - g_tp) * idt                      # time adjoint
    grad_u -= alpha * (g_xp + g_xm) * idx2             # x neighbors
    grad_u -= alpha * (g_yp + g_ym) * idy2             # y neighbors
    grad_u -= alpha * (g_zp + g_zm) * idz2             # z neighbors

    st = Nx * Ny * Nz; sx = Ny * Nz; sy = Nz
    base = it * st + ix * sx + iy * sy + iz
    tl.store(grad_U_ptr + base, grad_u, mask=mask)


class _Heat3DTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, U, dx, dy, dz, dt, alpha_val):
        U = U.contiguous()
        Nt, Nx, Ny, Nz = U.shape
        N_total = (Nt - 2) * (Nx - 2) * (Ny - 2) * (Nz - 2)

        res = torch.empty(N_total, device=U.device, dtype=U.dtype)
        grid = lambda meta: ((N_total + meta['BLOCK'] - 1) // meta['BLOCK'],)
        heat3d_fwd_kernel[grid](U, res, Nt, Nx, Ny, Nz, dx, dy, dz, dt, alpha_val, N_total)

        ctx.res = res
        ctx.dx, ctx.dy, ctx.dz, ctx.dt, ctx.alpha_val = dx, dy, dz, dt, alpha_val
        ctx.shape = (Nt, Nx, Ny, Nz)
        return (res**2).mean()

    @staticmethod
    def backward(ctx, grad_out):
        Nt, Nx, Ny, Nz = ctx.shape
        res = ctx.res
        dx, dy, dz, dt, alpha_val = ctx.dx, ctx.dy, ctx.dz, ctx.dt, ctx.alpha_val
        N_total = res.numel()

        scale = (2.0 / N_total) * grad_out
        G = res * scale

        grad_u = torch.zeros(Nt, Nx, Ny, Nz, device=res.device, dtype=res.dtype)
        grid = lambda meta: ((N_total + meta['BLOCK'] - 1) // meta['BLOCK'],)
        heat3d_bwd_kernel[grid](G, grad_u, Nt, Nx, Ny, Nz, dx, dy, dz, dt, alpha_val, N_total)

        # Boundary contributions
        Ni_nx, Ni_ny, Ni_nz = Nx-2, Ny-2, Nz-2
        G_4d = G.reshape(Nt-2, Ni_nx, Ni_ny, Ni_nz)
        idt = 1.0 / (2.0*dt)
        idx2 = 1.0 / (dx*dx)
        idy2 = 1.0 / (dy*dy)
        idz2 = 1.0 / (dz*dz)

        # Time boundaries
        grad_u[0, 1:-1, 1:-1, 1:-1] += -G_4d[0] * idt
        grad_u[Nt-1, 1:-1, 1:-1, 1:-1] += G_4d[-1] * idt
        # X boundaries
        grad_u[1:-1, 0, 1:-1, 1:-1] += -G_4d[:, 0, :, :] * alpha_val * idx2
        grad_u[1:-1, Nx-1, 1:-1, 1:-1] += -G_4d[:, -1, :, :] * alpha_val * idx2
        # Y boundaries
        grad_u[1:-1, 1:-1, 0, 1:-1] += -G_4d[:, :, 0, :] * alpha_val * idy2
        grad_u[1:-1, 1:-1, Ny-1, 1:-1] += -G_4d[:, :, -1, :] * alpha_val * idy2
        # Z boundaries
        grad_u[1:-1, 1:-1, 1:-1, 0] += -G_4d[:, :, :, 0] * alpha_val * idz2
        grad_u[1:-1, 1:-1, 1:-1, Nz-1] += -G_4d[:, :, :, -1] * alpha_val * idz2

        return grad_u, None, None, None, None, None


def heat3d_residual_triton(U, dx, dy, dz, dt, alpha_val):
    return _Heat3DTriton.apply(U.contiguous(), dx, dy, dz, dt, alpha_val)


if __name__ == "__main__":
    import numpy as np
    device = "cuda"
    dtype = torch.float64
    Nt, Nx, Ny, Nz = 10, 32, 32, 32
    alpha_val = 0.05
    dx = np.pi / Nx
    dy = np.pi / Ny
    dz = np.pi / Nz
    dt = 1.0 / (Nt - 1)

    x = torch.arange(Nx, device=device, dtype=dtype) * dx
    y = torch.arange(Ny, device=device, dtype=dtype) * dy
    z = torch.arange(Nz, device=device, dtype=dtype) * dz
    t = torch.linspace(0, 1, Nt, device=device, dtype=dtype)
    TT, X, Y, Z = torch.meshgrid(t, x, y, z, indexing='ij')

    # Exact: u = exp(-12*alpha*t)*sin(2x)*sin(2y)*sin(2z)
    U_exact = torch.exp(-12*alpha_val*TT) * torch.sin(2*X) * torch.sin(2*Y) * torch.sin(2*Z)

    # PyTorch FD
    def pde_pt(U, dx, dy, dz, dt):
        u_t  = (U[2:,1:-1,1:-1,1:-1] - U[:-2,1:-1,1:-1,1:-1]) / (2*dt)
        u_xx = (U[1:-1,2:,1:-1,1:-1] - 2*U[1:-1,1:-1,1:-1,1:-1] + U[1:-1,:-2,1:-1,1:-1]) / (dx**2)
        u_yy = (U[1:-1,1:-1,2:,1:-1] - 2*U[1:-1,1:-1,1:-1,1:-1] + U[1:-1,1:-1,:-2,1:-1]) / (dy**2)
        u_zz = (U[1:-1,1:-1,1:-1,2:] - 2*U[1:-1,1:-1,1:-1,1:-1] + U[1:-1,1:-1,1:-1,:-2]) / (dz**2)
        res = u_t - alpha_val*(u_xx + u_yy + u_zz)
        return (res**2).mean()

    U1 = U_exact.clone().requires_grad_(True)
    U2 = U_exact.clone().requires_grad_(True)
    loss_pt = pde_pt(U1, dx, dy, dz, dt)
    loss_tr = heat3d_residual_triton(U2, dx, dy, dz, dt, alpha_val)
    print(f"Forward rel_err: {abs(loss_pt.item()-loss_tr.item())/(abs(loss_pt.item())+1e-12):.2e}")

    loss_pt.backward(); loss_tr.backward()
    err = (U1.grad - U2.grad).abs().max().item()
    print(f"Grad max err: {err:.2e}")
    print(f"{'PASS' if err < 1e-8 else 'FAIL'}")
