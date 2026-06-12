"""Allen-Cahn Equation: u_t = ε*u_xx + u - u³ + f(x,t).

1D+T reaction-diffusion. Manufactured solution:
  u_exact = exp(-t) * sin(πx)
  f = u*(ε*π² - 2) + u³
Domain: [-1, 1] × [0, 1]. Dirichlet BC u(±1)=0.
"""
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CASE_NAME = "allen_cahn"
Nx, Nt = 256, 100
eps = 0.01
GRID_SHAPE = (Nt, Nx)
MLP_THRESHOLD = 1e-4
CNN_THRESHOLD = 1e-4


# ─── Exact Solution & Forcing ────────────────────────────────────────────────
def _exact_u(X, T):
    return torch.exp(-T) * torch.sin(np.pi * X)

def _forcing(X, T):
    u = _exact_u(X, T)
    return u * (eps * np.pi**2 - 2.0) + u**3


# ─── Models ──────────────────────────────────────────────────────────────────
class MLP(nn.Module):
    def __init__(self, width=128, depth=5):
        super().__init__()
        layers = [nn.Linear(2, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.Tanh()]
        self.net = nn.Sequential(*layers)
        self.out_u = nn.Linear(width, 1)

    def forward(self, xt):
        h = self.net(xt)
        return self.out_u(h).squeeze(-1)


class PhyCNN(nn.Module):
    """1D CNN: (X, T) -> u on [Nt, Nx]"""
    def __init__(self, channels=32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(2, channels, kernel_size=5, padding=2), nn.Tanh(),
            nn.Conv1d(channels, channels, kernel_size=5, padding=2), nn.Tanh(),
            nn.Conv1d(channels, channels, kernel_size=5, padding=2), nn.Tanh(),
            nn.Conv1d(channels, 1, kernel_size=5, padding=2),
        )

    def forward(self, X, T):
        inputs = torch.stack([X, T], dim=1)
        out = self.enc(inputs)
        return out[:, 0]


def make_mlp():
    return MLP()

def make_cnn():
    return PhyCNN()


# ─── Grid & Context ──────────────────────────────────────────────────────────
def make_context(device="cuda"):
    dx = 2.0 / (Nx - 1)
    dt = 1.0 / (Nt - 1)
    x = torch.linspace(-1, 1, Nx, device=device)
    t = torch.linspace(0, 1, Nt, device=device)
    T, X = torch.meshgrid(t, x, indexing='ij')
    U_exact = _exact_u(X, T)
    F = _forcing(X, T)
    xt = torch.stack([X.flatten(), T.flatten()], dim=1)
    return {"X": X, "Y": T, "T": T, "dx": dx, "dt": dt,
            "xt": xt, "U_exact": U_exact, "F": F}


# ─── Inference ───────────────────────────────────────────────────────────────
def infer(model, ctx):
    inner = getattr(model, '_orig_mod', model)
    if isinstance(inner, PhyCNN):
        U = model(ctx["X"], ctx["T"])
    else:
        U = model(ctx["xt"]).reshape(Nt, Nx)
    return U


# ─── BC/IC ───────────────────────────────────────────────────────────────────
def _ic_loss(U, X):
    """IC: u(x,0) = sin(πx)."""
    return ((U[0] - _exact_u(X[0], torch.tensor(0.0, device=U.device)))**2).mean()


def _bc_loss(U):
    """Dirichlet BC: u(-1,t)=u(1,t)=0."""
    return (U[:, 0]**2 + U[:, -1]**2).mean()


# ─── PDE Residual (FD) ───────────────────────────────────────────────────────
def _pde_residual_fd(U, F, dx, dt):
    uc = U[1:-1, 1:-1]
    u_t  = (U[2:, 1:-1] - U[:-2, 1:-1]) / (2 * dt)
    u_xx = (U[1:-1, 2:] - 2 * uc + U[1:-1, :-2]) / dx**2
    fc = F[1:-1, 1:-1]
    res = u_t - eps * u_xx - uc + uc**3 - fc
    return (res**2).mean()


# ─── Loss functions ──────────────────────────────────────────────────────────
def loss_vanilla(model, ctx):
    xt_g = ctx["xt"].detach().requires_grad_(True)
    u_g = model(xt_g).reshape(Nt, Nx)
    # First order
    gu = torch.autograd.grad(u_g.sum(), xt_g, create_graph=True)[0]
    u_x = gu[:, 0].reshape(Nt, Nx)
    u_t = gu[:, 1].reshape(Nt, Nx)
    # Second order
    u_xx = torch.autograd.grad(u_x.sum(), xt_g, create_graph=True)[0][:, 0].reshape(Nt, Nx)
    # PDE
    uc = u_g[1:-1, 1:-1]
    fc = ctx["F"][1:-1, 1:-1]
    res = u_t[1:-1, 1:-1] - eps * u_xx[1:-1, 1:-1] - uc + uc**3 - fc
    return (res**2).mean() + 10 * _ic_loss(u_g, ctx["X"]) + 10 * _bc_loss(u_g)


def loss_canpinn(model, ctx):
    U = infer(model, ctx)
    return _pde_residual_fd(U, ctx["F"], ctx["dx"], ctx["dt"]) + \
           10 * _ic_loss(U, ctx["X"]) + 10 * _bc_loss(U)


def loss_triton(model, ctx):
    from kernels.stencil_2d_allencahn import allencahn_residual_triton
    U = infer(model, ctx)
    return allencahn_residual_triton(U, ctx["F"], ctx["dx"], ctx["dt"], eps) + \
           10 * _ic_loss(U, ctx["X"]) + 10 * _bc_loss(U)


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
    ti = Nt // 2

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(Up[ti], label='PINN'); axes[0].plot(Ue[ti], '--', label='Exact')
    axes[0].set_title(f'Slice at t={ti}/{Nt}'); axes[0].legend()
    im = axes[1].imshow(Up.T, aspect='auto', origin='lower', cmap='RdBu_r')
    plt.colorbar(im, ax=axes[1]); axes[1].set_title('Prediction')
    im2 = axes[2].imshow(np.abs(Up - Ue).T, aspect='auto', origin='lower', cmap='hot_r')
    plt.colorbar(im2, ax=axes[2]); axes[2].set_title('|Error|')

    plt.suptitle(f'Allen-Cahn ({name}) | L2={l2:.2e}', fontsize=14)
    plt.tight_layout()
    plt.savefig(out_dir / f"solution_{name}.png", dpi=150)
    plt.close()


def bytes_per_step():
    return Nt * Nx * 4 * 10  # U × grid × float32 × stencil accesses

# Aliases
pde_residual_pytorch = _pde_residual_fd
