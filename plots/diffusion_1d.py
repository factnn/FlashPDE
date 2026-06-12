"""Plotting for diffusion_1d."""
from pathlib import Path
import sys; sys.path.insert(0, str(Path(__file__).parent.parent))
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plots import (
    BACKEND_COLORS, BACKEND_LABELS, BACKEND_LINESTYLES,
    MLP_BACKENDS, CNN_BACKENDS, save_fig,
    load_loss_histories_from_csv, plot_loss_curves
)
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
        print(f"  No checkpoints found in {model_dir}")
    else:
        Nt = physics.Nt
        x_np = ctx["X"][0].cpu().numpy()
        t_np = ctx["T"][:, 0].cpu().numpy()
        u_exact = physics._exact_u(ctx["X"], ctx["T"]).cpu().numpy()

        predictions = {}
        for backend, model in models.items():
            with torch.no_grad():
                predictions[backend] = physics.infer(model, ctx).cpu().numpy()

        # Time slices adapted to actual Nt
        t_indices = [0, Nt // 4, Nt // 2, 3 * Nt // 4, Nt - 1]
        colors = plt.cm.viridis(np.linspace(0, 1, len(t_indices)))

        for backend, u_pred in predictions.items():
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            label = BACKEND_LABELS.get(backend, backend)

            # Spacetime contourf
            im = axes[0].contourf(x_np, t_np, u_pred, levels=50, cmap='RdBu_r')
            plt.colorbar(im, ax=axes[0])
            axes[0].set_xlabel('x'); axes[0].set_ylabel('t')
            axes[0].set_title(f'{label}')

            # Time slices
            for ti, c in zip(t_indices, colors):
                axes[1].plot(x_np, u_pred[ti], color=c, lw=2, label=f't={t_np[ti]:.2f}')
                axes[1].plot(x_np, u_exact[ti], color=c, lw=1.5, ls='--')
            l2 = np.linalg.norm(u_pred - u_exact) / (np.linalg.norm(u_exact) + 1e-12)
            axes[1].set_title(f'Slices (L2={l2:.2e})')
            axes[1].legend(fontsize=7); axes[1].grid(True, alpha=0.3)

            plt.suptitle(f'Diffusion 1D — {label}', fontsize=12)
            plt.tight_layout()
            save_fig(fig, out_dir, f"solution_{backend}")

        # Combined comparison at t_mid
        ti_mid = Nt // 2
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for ax, group, title in [(axes[0], MLP_BACKENDS, 'MLP'), (axes[1], CNN_BACKENDS, 'CNN')]:
            ax.plot(x_np, u_exact[ti_mid], 'k--', lw=2.5, label='Exact', zorder=10)
            for b in group:
                if b in predictions:
                    ax.plot(x_np, predictions[b][ti_mid],
                            color=BACKEND_COLORS[b], ls=BACKEND_LINESTYLES[b],
                            lw=1.5, label=BACKEND_LABELS[b])
            ax.set_xlabel('x'); ax.set_ylabel('u')
            ax.set_title(f'{title} at t={t_np[ti_mid]:.2f}')
            ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
        plt.suptitle('Diffusion 1D — Solution Comparison', fontsize=13)
        plt.tight_layout()
        save_fig(fig, out_dir, "solution_comparison")

    histories = load_loss_histories_from_csv(model_dir)
    if histories:
        plot_loss_curves(histories, out_dir, title="Diffusion 1D",
                         mlp_threshold=0.02, cnn_threshold=0.002)


if __name__ == "__main__":
    import cases.diffusion_1d.physics as physics
    plot_from_checkpoints(physics, "output/diffusion_1d/figures")

