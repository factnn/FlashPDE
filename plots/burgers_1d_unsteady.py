"""Plotting for 1D Burgers Unsteady case.

Figures:
- 7 individual spacetime contourf + multi-slice plots
- solution_exact: exact solution (same format)
- solution_fdm: Crank-Nicolson FDM reference (same format)
- 1 combined multi-slice comparison (includes exact + FDM)
- error_comparison: |pred - exact| for all methods side by side
- Pointwise error at final time
- Loss curves (from common)
"""
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from plots import (
    BACKEND_COLORS, BACKEND_LABELS, BACKEND_LINESTYLES,
    ALL_BACKENDS, MLP_BACKENDS, CNN_BACKENDS, save_fig,
    load_loss_histories_from_csv, plot_loss_curves
)

SLICES = [(0, 't=0'), (25, 't=0.25'), (50, 't=0.5'), (75, 't=0.75'), (99, 't=1.0')]


def _plot_solution_single(x_np, t_np, u_pred, u_exact, label, out_dir, save_name):
    """Plot spacetime contourf + exact + slices for one solution."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    l2 = np.linalg.norm(u_pred - u_exact) / (np.linalg.norm(u_exact) + 1e-12)

    im = axes[0].contourf(x_np, t_np, u_pred, levels=50, cmap='RdBu_r')
    plt.colorbar(im, ax=axes[0])
    axes[0].set_xlabel('x'); axes[0].set_ylabel('t')
    axes[0].set_title(f'{label}')

    im2 = axes[1].contourf(x_np, t_np, u_exact, levels=50, cmap='RdBu_r')
    plt.colorbar(im2, ax=axes[1])
    axes[1].set_xlabel('x'); axes[1].set_ylabel('t')
    axes[1].set_title('Exact')

    colors = plt.cm.viridis(np.linspace(0, 1, len(SLICES)))
    for (ti, tlabel), c in zip(SLICES, colors):
        if ti < len(u_pred):
            axes[2].plot(x_np, u_pred[ti], color=c, lw=2, label=f'{tlabel}')
            axes[2].plot(x_np, u_exact[ti], color=c, lw=1.5, ls='--')
    axes[2].set_title(f'Slices (L2={l2:.2e})')
    axes[2].legend(fontsize=7, ncol=2); axes[2].grid(True, alpha=0.3)

    plt.suptitle(f'1D Unsteady Burgers — {label}', fontsize=12)
    plt.tight_layout()
    save_fig(fig, out_dir, save_name)


def plot_all(physics, ctx, models, u_exact, out_dir):
    """Generate all plots for burgers_1d_unsteady."""
    out_dir = Path(out_dir)
    x_np = ctx["X"][0].cpu().numpy()
    t_np = ctx["T"][:, 0].cpu().numpy()

    predictions = {}
    for backend, model in models.items():
        with torch.no_grad():
            u_pred = physics.infer(model, ctx)
        predictions[backend] = u_pred.cpu().numpy()

    # Compute FDM reference (Crank-Nicolson)
    from solvers.burgers_1d import solve as cn_solve
    u_fdm, _, _ = cn_solve(Nx=len(x_np), Nt=len(t_np), nu=physics.nu)

    # --- Individual plots (7 backends) ---
    for backend, u_pred in predictions.items():
        label = BACKEND_LABELS.get(backend, backend)
        _plot_solution_single(x_np, t_np, u_pred, u_exact, label, out_dir, f"solution_{backend}")

    # --- Exact solution figure ---
    _plot_solution_single(x_np, t_np, u_exact, u_exact, 'Exact (MOL+RK45)', out_dir, 'solution_exact')

    # --- FDM reference figure ---
    _plot_solution_single(x_np, t_np, u_fdm, u_exact, 'FDM (Crank-Nicolson)', out_dir, 'solution_fdm')

    # --- Combined slice comparison (all methods + exact + FDM at t=0.5) ---
    ti_compare = 50
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, group, title in [(axes[0], MLP_BACKENDS, 'MLP'), (axes[1], CNN_BACKENDS, 'CNN')]:
        ax.plot(x_np, u_exact[ti_compare], 'k-', lw=2.5, label='Exact', zorder=10)
        ax.plot(x_np, u_fdm[ti_compare], 'k--', lw=1.5, label='FDM (C-N)', zorder=9)
        for backend in group:
            if backend in predictions:
                ax.plot(x_np, predictions[backend][ti_compare],
                        color=BACKEND_COLORS[backend], ls=BACKEND_LINESTYLES[backend],
                        lw=1.5, label=BACKEND_LABELS[backend])
        ax.set_xlabel('x'); ax.set_ylabel('u')
        ax.set_title(f'{title} at t=0.5')
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    plt.suptitle('1D Unsteady Burgers — Solution at t=0.5', fontsize=13)
    plt.tight_layout()
    save_fig(fig, out_dir, "solution_comparison")

    # --- Error comparison: |pred - exact| for all 9 (7 + FDM + exact) at final time ---
    all_methods = list(predictions.items()) + [('fdm', u_fdm), ('exact', u_exact)]
    labels_err = {**BACKEND_LABELS, 'fdm': 'FDM (C-N)', 'exact': 'Exact'}
    colors_err = {**BACKEND_COLORS, 'fdm': '#333333', 'exact': '#aaaaaa'}
    ls_err = {**BACKEND_LINESTYLES, 'fdm': ':', 'exact': '-'}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, group, title in [(axes[0], list(MLP_BACKENDS) + ['fdm'], 'MLP + FDM'),
                              (axes[1], list(CNN_BACKENDS) + ['exact'], 'CNN + Exact')]:
        for b in group:
            u = dict(all_methods).get(b)
            if u is None: continue
            err = np.abs(u[-1] - u_exact[-1])
            ax.plot(x_np, err, color=colors_err.get(b, 'gray'),
                    ls=ls_err.get(b, '-'), lw=1.5, label=labels_err.get(b, b))
        ax.set_xlabel('x'); ax.set_ylabel('|error| at t=1.0')
        ax.set_title(f'Pointwise Error — {title}')
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
        ax.set_yscale('log')
    plt.suptitle('1D Unsteady Burgers — Error vs Exact at t=1.0', fontsize=13)
    plt.tight_layout()
    save_fig(fig, out_dir, "error_comparison")


def plot_from_checkpoints(physics, out_dir, model_dir=None):
    """Load checkpoints and generate plots."""
    import sys; sys.path.insert(0, str(Path(__file__).parent.parent))
    from engine.utils import BACKENDS

    if model_dir is None:
        model_dir = Path(__file__).parent.parent / "output" / physics.CASE_NAME
    model_dir = Path(model_dir)

    ctx = physics.make_context("cuda")
    models = {}

    for backend in BACKENDS:
        ckpt = model_dir / f"model_{backend}.pt"
        if ckpt.exists():
            is_cnn = "cnn" in backend
            model = physics.make_cnn() if is_cnn else physics.make_mlp()
            model.load_state_dict(torch.load(ckpt, map_location="cuda"))
            model = model.cuda().eval()
            models[backend] = model

    if models:
        x_np = ctx["X"][0].cpu().numpy()
        t_np = ctx["T"][:, 0].cpu().numpy()
        u_exact = physics._exact_solution(x_np, t_np)
        plot_all(physics, ctx, models, u_exact, out_dir)
    else:
        print(f"  No checkpoints found in {model_dir}")

    # Loss curves from CSV
    histories = load_loss_histories_from_csv(model_dir)
    if histories:
        plot_loss_curves(histories, out_dir, title="1D Unsteady Burgers",
                         mlp_threshold=1e-3, cnn_threshold=2e-4)


if __name__ == "__main__":
    import sys; sys.path.insert(0, str(Path(__file__).parent.parent))
    import cases.burgers_1d_unsteady.physics as physics
    plot_from_checkpoints(physics, "output/burgers_1d_unsteady/figures")
