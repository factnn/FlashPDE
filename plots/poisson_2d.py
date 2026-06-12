"""Plotting for poisson_2d (contourf pred vs exact + error)."""
from pathlib import Path
import sys; sys.path.insert(0, str(Path(__file__).parent.parent))
from plots.ldc_2d import plot_from_checkpoints as _plot_ldc

# Poisson 2D plots similar to LDC but simpler (single field u)
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plots import BACKEND_COLORS, BACKEND_LABELS, ALL_BACKENDS, MLP_BACKENDS, CNN_BACKENDS, save_fig, load_loss_histories_from_csv, plot_loss_curves
from engine.utils import BACKENDS


def plot_from_checkpoints(physics, out_dir, model_dir=None):
    if model_dir is None:
        model_dir = Path(__file__).parent.parent / "output" / physics.CASE_NAME
    model_dir = Path(model_dir)
    out_dir = Path(out_dir)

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

    if not models:
        print(f"  No checkpoints in {model_dir}")
        return

    x_np = ctx["X"][:, 0].cpu().numpy()
    y_np = ctx["Y"][0, :].cpu().numpy()
    U_exact = physics._exact_u(ctx["X"], ctx["Y"]).cpu().numpy()

    predictions = {}
    for backend, model in models.items():
        with torch.no_grad():
            predictions[backend] = physics.infer(model, ctx).cpu().numpy()

    # Combined comparison: 2x4 grid
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for idx, (backend, U_pred) in enumerate(predictions.items()):
        if idx >= 7: break
        ax = axes[idx // 4, idx % 4]
        im = ax.contourf(x_np, y_np, U_pred.T, levels=20, cmap='RdBu_r')
        l2 = np.linalg.norm(U_pred - U_exact) / (np.linalg.norm(U_exact) + 1e-12)
        ax.set_title(f'{BACKEND_LABELS.get(backend, backend)[:12]}\nL2={l2:.1e}', fontsize=8)
        ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    # Last: exact
    ax = axes[1, 3]
    ax.contourf(x_np, y_np, U_exact.T, levels=20, cmap='RdBu_r')
    ax.set_title('Exact', fontsize=8); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    plt.suptitle('2D Poisson — All Methods', fontsize=13)
    plt.tight_layout()
    save_fig(fig, out_dir, "solution_comparison")

    # Pointwise error field (unified colorbar)
    # First pass: find global max error
    all_errors = []
    for idx, (backend, U_pred) in enumerate(predictions.items()):
        if idx >= 7: break
        all_errors.append(np.abs(U_pred - U_exact).max())
    vmax_err = max(all_errors)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for idx, (backend, U_pred) in enumerate(predictions.items()):
        if idx >= 7: break
        ax = axes[idx // 4, idx % 4]
        err = np.abs(U_pred - U_exact)
        im = ax.contourf(x_np, y_np, err.T, levels=np.linspace(0, vmax_err, 21), cmap='hot_r')
        l2 = np.linalg.norm(U_pred - U_exact) / (np.linalg.norm(U_exact) + 1e-12)
        ax.set_title(f'{BACKEND_LABELS.get(backend, backend)[:12]}\nL2={l2:.1e}', fontsize=8)
        ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    # Turn off last panel, add shared colorbar
    axes[1, 3].axis('off')
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)
    plt.suptitle('2D Poisson — Pointwise Error |u_pred - u_exact|', fontsize=13)
    plt.tight_layout()
    save_fig(fig, out_dir, "error_field")

    # --- Exact solution standalone figure ---
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.contourf(x_np, y_np, U_exact.T, levels=30, cmap='RdBu_r')
    plt.colorbar(im, ax=ax)
    ax.set_title('Exact: u(x,y)'); ax.set_aspect('equal')
    ax.set_xlabel('x'); ax.set_ylabel('y')
    plt.suptitle(f'{physics.CASE_NAME.replace("_"," ").title()} — Exact Solution', fontsize=12)
    plt.tight_layout()
    save_fig(fig, out_dir, "solution_exact")

    # Loss curves from CSV
    histories = load_loss_histories_from_csv(model_dir)
    if histories:
        plot_loss_curves(histories, out_dir, title="Poisson 2D", mlp_threshold=0.08, cnn_threshold=None)


if __name__ == "__main__":
    import cases.poisson_2d.physics as physics
    plot_from_checkpoints(physics, "output/poisson_2d/figures")
