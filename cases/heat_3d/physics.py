"""3D Heat Equation (pure diffusion, smooth exponential decay).

PDE: u_t = alpha*(u_xx + u_yy + u_zz), alpha=0.05.
Exact: u = exp(-12*alpha*t)*sin(2x)*sin(2y)*sin(2z).
Domain: [0, pi]³ x [0, 1], periodic BC.
Grid: 32³×10 (same as tgv_3d for fair comparison).
"""
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ─── Constants ───────────────────────────────────────────────────────────────
CASE_NAME = "heat_3d"
alpha = 0.05
Nx, Ny, Nz, Nt = 32, 32, 32, 10
GRID_SHAPE = (Nt, Nx, Ny, Nz)
MLP_THRESHOLD = 1e-3
CNN_THRESHOLD = 1e-3


# ─── Models ──────────────────────────────────────────────────────────────────
class MLP(nn.Module):
    """Point-wise MLP: (x,y,z,t) -> u"""
    def __init__(self, width=128, depth=5):
        super().__init__()
        layers = [nn.Linear(4, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.Tanh()]
        self.net = nn.Sequential(*layers)
        self.out_u = nn.Linear(width, 1)

    def forward(self, xyzt):
        h = self.net(xyzt)
        return self.out_u(h).squeeze(-1)


class PhyCNN(nn.Module):
    """Grid-based 3D conv network: (X,Y,Z,T) -> U"""
    def __init__(self, channels=32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv3d(4, channels, kernel_size=5, padding=2), nn.Tanh(),
            nn.Conv3d(channels, channels, kernel_size=5, padding=2), nn.Tanh(),
            nn.Conv3d(channels, channels, kernel_size=5, padding=2), nn.Tanh(),
            nn.Conv3d(channels, 1, kernel_size=5, padding=2),
        )

    def forward(self, X, Y, Z, T):
        inputs = torch.stack([X, Y, Z, T], dim=1)
        out = self.enc(inputs)
        return out[:, 0]


def make_mlp():
    return MLP()

def make_cnn():
    return PhyCNN()


# ─── Grid & Context ──────────────────────────────────────────────────────────
def make_context(device="cuda"):
    dx = np.pi / Nx
    dy = np.pi / Ny
    dz = np.pi / Nz
    x = torch.arange(Nx, device=device) * dx
    y = torch.arange(Ny, device=device) * dy
    z = torch.arange(Nz, device=device) * dz
    t = torch.linspace(0, 1, Nt, device=device)
    TT, X, Y, Z = torch.meshgrid(t, x, y, z, indexing='ij')
    dt = float(t[1] - t[0])
    xyzt = torch.stack([X.flatten(), Y.flatten(), Z.flatten(), TT.flatten()], dim=1)
    # Exact: u = exp(-12*alpha*t)*sin(2x)*sin(2y)*sin(2z)
    # Decay rate: k²=4+4+4=12, so lambda = alpha*12
    U_exact = torch.exp(-12*alpha*TT) * torch.sin(2*X) * torch.sin(2*Y) * torch.sin(2*Z)
    return {"X": X, "Y": Y, "Z": Z, "T": TT, "dx": dx, "dy": dy, "dz": dz, "dt": dt,
            "xyzt": xyzt, "U_exact": U_exact}


# ─── Inference ───────────────────────────────────────────────────────────────
def infer(model, ctx):
    inner = getattr(model, '_orig_mod', model)
    if isinstance(inner, PhyCNN):
        U = model(ctx["X"], ctx["Y"], ctx["Z"], ctx["T"])
    else:
        U = model(ctx["xyzt"]).reshape(Nt, Nx, Ny, Nz)
    return U


# ─── PDE helpers ─────────────────────────────────────────────────────────────
def _pde_residual_fd(U, dx, dy, dz, dt):
    """u_t - alpha*(u_xx + u_yy + u_zz) via central differences."""
    u_t  = (U[2:,1:-1,1:-1,1:-1] - U[:-2,1:-1,1:-1,1:-1]) / (2*dt)
    u_xx = (U[1:-1,2:,1:-1,1:-1] - 2*U[1:-1,1:-1,1:-1,1:-1] + U[1:-1,:-2,1:-1,1:-1]) / (dx**2)
    u_yy = (U[1:-1,1:-1,2:,1:-1] - 2*U[1:-1,1:-1,1:-1,1:-1] + U[1:-1,1:-1,:-2,1:-1]) / (dy**2)
    u_zz = (U[1:-1,1:-1,1:-1,2:] - 2*U[1:-1,1:-1,1:-1,1:-1] + U[1:-1,1:-1,1:-1,:-2]) / (dz**2)
    res = u_t - alpha*(u_xx + u_yy + u_zz)
    return (res**2).mean()


def _ic_bc_loss(U, U_exact):
    """IC at t=0 + periodic BC on all 3 spatial axes."""
    ic = ((U[0] - U_exact[0])**2).mean()
    bc_x = ((U[:, 0, :, :] - U[:, -1, :, :])**2).mean()
    bc_y = ((U[:, :, 0, :] - U[:, :, -1, :])**2).mean()
    bc_z = ((U[:, :, :, 0] - U[:, :, :, -1])**2).mean()
    return ic + bc_x + bc_y + bc_z


# ─── Loss functions ──────────────────────────────────────────────────────────
def loss_vanilla(model, ctx):
    xyzt_g = ctx["xyzt"].detach().requires_grad_(True)
    u_g = model(xyzt_g).reshape(Nt, Nx, Ny, Nz)
    gu = torch.autograd.grad(u_g.sum(), xyzt_g, create_graph=True)[0]
    u_x = gu[:, 0].reshape(Nt, Nx, Ny, Nz)
    u_y = gu[:, 1].reshape(Nt, Nx, Ny, Nz)
    u_z = gu[:, 2].reshape(Nt, Nx, Ny, Nz)
    u_t = gu[:, 3].reshape(Nt, Nx, Ny, Nz)
    u_xx = torch.autograd.grad(u_x.sum(), xyzt_g, create_graph=True)[0][:, 0].reshape(Nt, Nx, Ny, Nz)
    u_yy = torch.autograd.grad(u_y.sum(), xyzt_g, create_graph=True)[0][:, 1].reshape(Nt, Nx, Ny, Nz)
    u_zz = torch.autograd.grad(u_z.sum(), xyzt_g, create_graph=True)[0][:, 2].reshape(Nt, Nx, Ny, Nz)
    res = u_t - alpha*(u_xx + u_yy + u_zz)
    return (res**2).mean() + 10 * _ic_bc_loss(u_g, ctx["U_exact"])


def loss_canpinn(model, ctx):
    U = infer(model, ctx)
    return _pde_residual_fd(U, ctx["dx"], ctx["dy"], ctx["dz"], ctx["dt"]) + \
           10 * _ic_bc_loss(U, ctx["U_exact"])


def loss_triton(model, ctx):
    from kernels.stencil_3d_heat import heat3d_residual_triton
    U = infer(model, ctx)
    pde = heat3d_residual_triton(U, ctx["dx"], ctx["dy"], ctx["dz"], ctx["dt"], alpha)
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
    l2 = compute_l2_error(model, ctx)

    Up = U_pred.cpu().numpy()
    Ue = U_exact.cpu().numpy()
    ti = Nt // 2; zi = Nz // 2

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    im0 = axes[0].imshow(Up[ti,:,:,zi], cmap='RdBu_r', origin='lower')
    plt.colorbar(im0, ax=axes[0]); axes[0].set_title('PINN u (z=mid)')
    im1 = axes[1].imshow(Ue[ti,:,:,zi], cmap='RdBu_r', origin='lower')
    plt.colorbar(im1, ax=axes[1]); axes[1].set_title('Exact u (z=mid)')
    err_slice = np.abs(Up[ti,:,:,zi] - Ue[ti,:,:,zi])
    im2 = axes[2].imshow(err_slice, cmap='hot_r', origin='lower')
    plt.colorbar(im2, ax=axes[2]); axes[2].set_title('|Error|')

    plt.suptitle(f'Heat 3D ({name}) | t={ti}/{Nt}, z={zi} | L2={l2:.2e}', fontsize=14)
    plt.tight_layout()
    plt.savefig(out_dir / f"solution_{name}.png", dpi=150)
    plt.close()


def bytes_per_step():
    return Nt * Nx * Ny * Nz * 4 * 14  # U × grid × float32 × stencil accesses

# Aliases for kernel verification scripts
pde_residual_pytorch = _pde_residual_fd
