"""2D Wave Equation (hyperbolic PDE with standing wave solution).

PDE: u_tt = c²*(u_xx + u_yy), c=1.0 (wave speed).
Exact: u = cos(ωt)*sin(kx)*sin(ky), ω² = c²(kx² + ky²).
Domain: [0, 2π] x [0, 2π] x [0, 1], periodic BC.
"""
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ─── Constants ───────────────────────────────────────────────────────────────
CASE_NAME = "wave_2d"
c = 1.0  # wave speed
kx, ky = 1.0, 1.0  # wave numbers
omega = c * np.sqrt(kx**2 + ky**2)  # angular frequency
Nx, Ny, Nt = 64, 64, 20
GRID_SHAPE = (Nt, Nx, Ny)
MLP_THRESHOLD = 1e-3
CNN_THRESHOLD = 1e-3


# ─── Models ──────────────────────────────────────────────────────────────────
class MLP(nn.Module):
    """Point-wise MLP: (x,y,t) -> u"""
    def __init__(self, width=128, depth=5):
        super().__init__()
        layers = [nn.Linear(3, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.Tanh()]
        self.net = nn.Sequential(*layers)
        self.out_u = nn.Linear(width, 1)

    def forward(self, xyt):
        h = self.net(xyt)
        return self.out_u(h).squeeze(-1)


class PhyCNN(nn.Module):
    """Grid-based CNN: (X, Y, T) -> U"""
    def __init__(self, channels=32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=5, padding=2), nn.Tanh(),
            nn.Conv2d(channels, channels, kernel_size=5, padding=2), nn.Tanh(),
            nn.Conv2d(channels, channels, kernel_size=5, padding=2), nn.Tanh(),
            nn.Conv2d(channels, 1, kernel_size=5, padding=2),
        )

    def forward(self, X, Y, T):
        inputs = torch.stack([X, Y, T], dim=1)  # [Nt, 3, Nx, Ny]
        out = self.enc(inputs)
        return out[:, 0, :, :]  # [Nt, Nx, Ny]


def make_mlp():
    return MLP()

def make_cnn():
    return PhyCNN()


# ─── Grid & Context ──────────────────────────────────────────────────────────
def make_context(device="cuda"):
    dx = 2.0 * np.pi / Nx
    dy = 2.0 * np.pi / Ny
    x = torch.arange(Nx, device=device) * dx
    y = torch.arange(Ny, device=device) * dy
    t = torch.linspace(0, 1, Nt, device=device)
    T, X, Y = torch.meshgrid(t, x, y, indexing='ij')
    dt = float(t[1] - t[0])
    xyt = torch.stack([X.flatten(), Y.flatten(), T.flatten()], dim=1)
    # Exact solution: u = cos(ωt)*sin(kx*x)*sin(ky*y)
    U_exact = torch.cos(omega*T) * torch.sin(kx*X) * torch.sin(ky*Y)
    return {"X": X, "Y": Y, "T": T, "dx": dx, "dy": dy, "dt": dt,
            "xyt": xyt, "U_exact": U_exact}


# ─── Inference ───────────────────────────────────────────────────────────────
def infer(model, ctx):
    inner = getattr(model, '_orig_mod', model)
    if isinstance(inner, PhyCNN):
        return model(ctx["X"], ctx["Y"], ctx["T"])
    else:
        return model(ctx["xyt"]).reshape(Nt, Nx, Ny)


# ─── PDE helpers ─────────────────────────────────────────────────────────────
def _pde_residual_fd(U, dx, dy, dt):
    """u_tt - c²*(u_xx + u_yy) via central differences."""
    u_tt = (U[2:,1:-1,1:-1] - 2*U[1:-1,1:-1,1:-1] + U[:-2,1:-1,1:-1]) / (dt*dt)
    u_xx = (U[1:-1,2:,1:-1] - 2*U[1:-1,1:-1,1:-1] + U[1:-1,:-2,1:-1]) / (dx*dx)
    u_yy = (U[1:-1,1:-1,2:] - 2*U[1:-1,1:-1,1:-1] + U[1:-1,1:-1,:-2]) / (dy*dy)
    res = u_tt - c*c*(u_xx + u_yy)
    return (res**2).mean()


def _ic_bc_loss(U, U_exact):
    """IC at t=0,1 + periodic BC."""
    # IC: match exact at t=0 and t=1 (both boundary time slices)
    ic0 = ((U[0] - U_exact[0])**2).mean()
    ic1 = ((U[-1] - U_exact[-1])**2).mean()
    # Periodic BC
    bc_x = ((U[:, 0, :] - U[:, -1, :])**2).mean()
    bc_y = ((U[:, :, 0] - U[:, :, -1])**2).mean()
    return ic0 + ic1 + bc_x + bc_y


# ─── Loss functions ──────────────────────────────────────────────────────────
def loss_vanilla(model, ctx):
    xyt_g = ctx["xyt"].detach().requires_grad_(True)
    u_g = model(xyt_g).reshape(Nt, Nx, Ny)
    gu = torch.autograd.grad(u_g.sum(), xyt_g, create_graph=True)[0]
    u_x = gu[:, 0].reshape(Nt, Nx, Ny)
    u_y = gu[:, 1].reshape(Nt, Nx, Ny)
    u_t = gu[:, 2].reshape(Nt, Nx, Ny)
    u_xx = torch.autograd.grad(u_x.sum(), xyt_g, create_graph=True)[0][:, 0].reshape(Nt, Nx, Ny)
    u_yy = torch.autograd.grad(u_y.sum(), xyt_g, create_graph=True)[0][:, 1].reshape(Nt, Nx, Ny)
    u_tt = torch.autograd.grad(u_t.sum(), xyt_g, create_graph=True)[0][:, 2].reshape(Nt, Nx, Ny)
    res = u_tt - c*c*(u_xx + u_yy)
    return (res**2).mean() + 10 * _ic_bc_loss(u_g, ctx["U_exact"])


def loss_canpinn(model, ctx):
    U = infer(model, ctx)
    return _pde_residual_fd(U, ctx["dx"], ctx["dy"], ctx["dt"]) + \
           10 * _ic_bc_loss(U, ctx["U_exact"])


def loss_triton(model, ctx):
    from kernels.stencil_2d_wave import wave2d_residual_triton
    U = infer(model, ctx)
    pde = wave2d_residual_triton(U, ctx["dx"], ctx["dy"], ctx["dt"], c)
    return pde + 10 * _ic_bc_loss(U, ctx["U_exact"])


# ─── Evaluation ──────────────────────────────────────────────────────────────
def compute_l2_error(model, ctx):
    with torch.no_grad():
        U_pred = infer(model, ctx)
    U_exact = ctx["U_exact"]
    err = torch.sqrt(((U_pred - U_exact)**2).sum())
    ref = torch.sqrt((U_exact**2).sum())
    return float(err / (ref + 1e-12))


def plot_solution(model, ctx, name, out_dir):
    out_dir = Path(out_dir)
    with torch.no_grad():
        U_pred = infer(model, ctx)
    U_exact = ctx["U_exact"]
    Up = U_pred.cpu().numpy()
    Ue = U_exact.cpu().numpy()
    l2 = compute_l2_error(model, ctx)

    x_np = ctx["X"][0, :, 0].cpu().numpy()
    y_np = ctx["Y"][0, 0, :].cpu().numpy()
    ti = Nt // 2

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    im0 = axes[0].contourf(x_np, y_np, Up[ti].T, levels=20, cmap='RdBu_r')
    plt.colorbar(im0, ax=axes[0]); axes[0].set_title('PINN u')
    im1 = axes[1].contourf(x_np, y_np, Ue[ti].T, levels=20, cmap='RdBu_r')
    plt.colorbar(im1, ax=axes[1]); axes[1].set_title('Exact u')
    err = np.abs(Up[ti] - Ue[ti])
    im2 = axes[2].contourf(x_np, y_np, err.T, levels=20, cmap='hot_r')
    plt.colorbar(im2, ax=axes[2]); axes[2].set_title('|Error|')

    plt.suptitle(f'Wave 2D ({name}) | t={ti}/{Nt} | L2={l2:.2e}', fontsize=14)
    plt.tight_layout()
    plt.savefig(out_dir / f"solution_{name}.png", dpi=150)
    plt.close()


def bytes_per_step():
    return Nt * Nx * Ny * 4 * 10  # U × grid × float32 × stencil accesses

# Aliases for kernel verification scripts
pde_residual_pytorch = _pde_residual_fd
