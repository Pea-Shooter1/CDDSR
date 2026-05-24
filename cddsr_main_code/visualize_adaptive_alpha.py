"""
CDDSR — Standalone visualization runner for the AdaptiveAlpha variant.

Loads a trained AdaptiveAlphaCDDSRModel checkpoint and produces six diagnostic
plots in the same serif / pastel palette as the paper figures
(`cddsr_alpha_sensitivity.pdf`, `cddsr_ddim_steps_sensitivity.pdf`):

    1. similarity_hist_normalized      — cos(h_int, h_bias) histogram
    2. tsne_disentanglement_normalized — t-SNE of h_int vs h_bias, colored by user pop
    3. alpha_calibration_stat_based    — adaptive alpha vs user historical pop
    4. adaptive_alpha_distribution     — alpha histogram + alpha-vs-pop scatter
    5. condition_shift_tsne            — t-SNE of condition at alpha ∈ {0, .2, .5, .8, 1}
    6. adaptive_vs_fixed_condition_tsne — adaptive condition vs fixed alpha=0.5

Usage:
    python visualize_adaptive_alpha.py \
        --data_path /path/to/dataset.pkl \
        --ckpt_path /path/to/best_adaptive_alpha.pth \
        --save_dir  /path/to/output_dir \
        [--dataset_tag beauty] [--max_samples 3000] [--no_tsne]

This script imports model/data utilities directly from `common_cddsr.py` and
`adaptive_alpha.py` so there is no duplicated logic.
"""

import argparse
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats as scipy_stats

# ---- project imports (these files must be on PYTHONPATH) ------------------
from common_cddsr import (
    DataTest,
    DataTrain,
    load_and_split_data,
    set_seed,
)
from adaptive_alpha import AdaptiveAlphaCDDSRModel, AdaptiveAlphaConfig


# ===========================================================================
# Style — keep in sync with cddsr_alpha_sensitivity.py / paper figures
# ===========================================================================
PALETTE = {
    "blue":   "#3A5F8A",   # h_int / HR
    "red":    "#A65148",   # h_bias / ARP / popularity hot
    "green":  "#3F7A4F",   # Tail / adaptive alpha
    "sand":   "#9B7530",   # secondary
    "grid":   "#D6DBE0",
    "ideal":  "#A65148",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 11,
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.9,
    "axes.edgecolor": "#444444",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "axes.labelcolor": "#222222",
})


def style_ax(ax, facecolor="#FBFBFC"):
    ax.set_facecolor(facecolor)
    ax.grid(True, linestyle=(0, (3, 3)), linewidth=0.6,
            color=PALETTE["grid"], zorder=0)
    for s in ax.spines.values():
        s.set_color("#666666")


# ===========================================================================
# Extract representations and per-sample alpha
# ===========================================================================
@torch.no_grad()
def extract_representations(model, dataloader, pop_map, device,
                            max_samples=3000):
    """Walk the loader and collect normalized h_int, h_bias, user pop,
    sequence-avg pop (tensor), and the statistics-based adaptive alpha.
    """
    model.eval()
    bag = {
        "h_int_n":   [],
        "h_bias_n":  [],
        "user_pop":  [],   # numpy mean over pop_map[item], for cross-check
        "seq_pop":   [],   # via model._compute_seq_avg_pop
        "alpha_u":   [],   # model._compute_adaptive_alpha
    }
    total = 0

    for seq, _ in dataloader:
        if seq.size(0) == 0:
            continue
        seq = seq.to(device)
        h_raw = model.encoder(seq)
        h_int = model.w_int(h_raw)
        h_bias = model.w_bias(h_raw)
        h_int_n = F.normalize(h_int, p=2, dim=-1)
        h_bias_n = F.normalize(h_bias, p=2, dim=-1)

        seq_avg_pop = model._compute_seq_avg_pop(seq)            # [B]
        alpha_u = model._compute_adaptive_alpha(seq)             # [B]

        # numpy reference using raw pop_map (sanity check / fallback color)
        seq_cpu = seq.cpu().numpy()
        user_pop_np = []
        for s in seq_cpu:
            valid = [i for i in s if i != 0]
            user_pop_np.append(
                float(np.mean([pop_map.get(i, 0.0) for i in valid]))
                if valid else 0.0
            )

        bag["h_int_n"].append(h_int_n.cpu().numpy())
        bag["h_bias_n"].append(h_bias_n.cpu().numpy())
        bag["user_pop"].extend(user_pop_np)
        bag["seq_pop"].append(seq_avg_pop.cpu().numpy())
        bag["alpha_u"].append(alpha_u.cpu().numpy())

        total += seq.size(0)
        if total >= max_samples:
            break

    h_int_n  = np.concatenate(bag["h_int_n"],  axis=0)
    h_bias_n = np.concatenate(bag["h_bias_n"], axis=0)
    user_pop = np.asarray(bag["user_pop"])
    seq_pop  = np.concatenate(bag["seq_pop"],  axis=0)
    alpha_u  = np.concatenate(bag["alpha_u"],  axis=0)

    print(f"[extract] collected {h_int_n.shape[0]} samples; "
          f"alpha_u in [{alpha_u.min():.3f}, {alpha_u.max():.3f}], "
          f"mean={alpha_u.mean():.3f}")
    return h_int_n, h_bias_n, user_pop, seq_pop, alpha_u


# ===========================================================================
# Individual plots
# ===========================================================================
def plot_similarity_hist(h_int_n, h_bias_n, save_path):
    sims = np.sum(h_int_n * h_bias_n, axis=1)
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=120)
    style_ax(ax)
    ax.hist(sims, bins=50, color=PALETTE["blue"], alpha=0.85,
            edgecolor="white", linewidth=0.4, zorder=3)
    ax.axvline(0.0, color=PALETTE["ideal"], ls="--", lw=1.2,
               label="ideal orthogonality (0.0)", zorder=4)
    ax.set_xlabel(r"$\cos(\hat{\mathbf{h}}_{\mathrm{int}},\ "
                  r"\hat{\mathbf{h}}_{\mathrm{bias}})$")
    ax.set_ylabel("count")
    ax.set_title("Disentanglement quality (normalized)",
                 fontsize=12, fontweight="bold", pad=8)
    ax.legend(frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight",
                facecolor="white", pad_inches=0.18)
    fig.savefig(save_path.replace(".png", ".pdf"),
                bbox_inches="tight", facecolor="white", pad_inches=0.18)
    plt.close(fig)
    print(f"  saved: {save_path}")

    # Also report mean/abs-mean for the caption
    print(f"    mean cos = {sims.mean():+.4f}, "
          f"mean |cos| = {np.abs(sims).mean():.4f}, "
          f"std = {sims.std():.4f}")


def _tsne(features, perplexity=30, seed=42):
    from sklearn.manifold import TSNE
    tsne = TSNE(n_components=2, perplexity=perplexity,
                random_state=seed, init="pca", learning_rate="auto")
    return tsne.fit_transform(features)


def plot_tsne_disentangle(h_int_n, h_bias_n, user_pop, save_path,
                          n_samples=2000, seed=42):
    n = min(n_samples, h_int_n.shape[0])
    rng = np.random.default_rng(seed)
    idx = rng.choice(h_int_n.shape[0], n, replace=False)

    combined = np.concatenate([h_int_n[idx], h_bias_n[idx]], axis=0)
    emb = _tsne(combined, perplexity=30, seed=seed)
    emb_int, emb_bias = emb[:n], emb[n:]
    pops = user_pop[idx]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=120)
    for ax, e, title in [
        (axes[0], emb_int,  r"$\hat{\mathbf{h}}_{\mathrm{int}}$ "
                            "(interest, normalized)"),
        (axes[1], emb_bias, r"$\hat{\mathbf{h}}_{\mathrm{bias}}$ "
                            "(bias, normalized)"),
    ]:
        style_ax(ax)
        sc = ax.scatter(e[:, 0], e[:, 1], c=pops, cmap="coolwarm",
                        s=10, alpha=0.75, edgecolor="none", zorder=3)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=6)
        ax.set_xticks([]); ax.set_yticks([])
        cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("user hist. pop.", fontsize=9.5)

    fig.suptitle("t-SNE of disentangled representations",
                 fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight",
                facecolor="white", pad_inches=0.2)
    fig.savefig(save_path.replace(".png", ".pdf"),
                bbox_inches="tight", facecolor="white", pad_inches=0.2)
    plt.close(fig)
    print(f"  saved: {save_path}")


def plot_alpha_calibration(user_pop, alpha_u, save_path, n_samples=3000):
    n = min(n_samples, len(user_pop))
    x = user_pop[:n]
    y = alpha_u[:n]
    slope, intercept, r, _, _ = scipy_stats.linregress(x, y)

    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=120)
    style_ax(ax)
    ax.scatter(x, y, c=x, cmap="coolwarm", s=10, alpha=0.55,
               edgecolor="none", zorder=3)
    xs = np.linspace(x.min(), x.max(), 100)
    ax.plot(xs, slope * xs + intercept, color=PALETTE["red"], lw=2.0,
            label=fr"linear fit, $R={r:+.3f}$", zorder=4)
    ax.set_xlabel("user historical popularity")
    ax.set_ylabel(r"adaptive $\alpha_u$")
    ax.set_title("Statistics-based adaptive "
                 r"$\alpha_u$ vs user popularity",
                 fontsize=12, fontweight="bold", pad=8)
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight",
                facecolor="white", pad_inches=0.18)
    fig.savefig(save_path.replace(".png", ".pdf"),
                bbox_inches="tight", facecolor="white", pad_inches=0.18)
    plt.close(fig)
    print(f"  saved: {save_path}")
    print(f"    Pearson R(alpha_u, user_pop) = {r:+.4f}")


def plot_alpha_distribution(user_pop, alpha_u, save_path, n_samples=3000):
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), dpi=120)

    style_ax(axes[0])
    axes[0].hist(alpha_u, bins=50, color=PALETTE["green"], alpha=0.85,
                 edgecolor="white", linewidth=0.4, zorder=3)
    mean_alpha = float(alpha_u.mean())
    axes[0].axvline(mean_alpha, color=PALETTE["red"], ls="--", lw=1.3,
                    label=fr"mean $={mean_alpha:.3f}$", zorder=4)
    axes[0].set_xlabel(r"adaptive $\alpha_u$")
    axes[0].set_ylabel("count")
    axes[0].set_title("Distribution of per-user adaptive "
                      r"$\alpha_u$",
                      fontsize=12, fontweight="bold", pad=8)
    axes[0].legend(frameon=False, fontsize=10)

    n = min(n_samples, len(user_pop))
    style_ax(axes[1])
    sc = axes[1].scatter(user_pop[:n], alpha_u[:n], c=user_pop[:n],
                         cmap="coolwarm", s=10, alpha=0.55,
                         edgecolor="none", zorder=3)
    axes[1].set_xlabel("user historical popularity")
    axes[1].set_ylabel(r"adaptive $\alpha_u$")
    axes[1].set_title("Per-sample "
                      r"$\alpha_u$ vs user popularity",
                      fontsize=12, fontweight="bold", pad=8)
    cbar = fig.colorbar(sc, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.set_label("user pop.", fontsize=9.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight",
                facecolor="white", pad_inches=0.18)
    fig.savefig(save_path.replace(".png", ".pdf"),
                bbox_inches="tight", facecolor="white", pad_inches=0.18)
    plt.close(fig)
    print(f"  saved: {save_path}")


def plot_condition_shift(h_int_n, h_bias_n, save_path,
                         alpha_grid=(0.0, 0.2, 0.5, 0.8, 1.0),
                         n_samples=1500, seed=42):
    n = min(n_samples, h_int_n.shape[0])
    rng = np.random.default_rng(seed)
    idx = rng.choice(h_int_n.shape[0], n, replace=False)
    a_int = h_int_n[idx]
    a_bias = h_bias_n[idx]

    blocks = []
    for a in alpha_grid:
        cond = a * a_int + (1.0 - a) * a_bias
        cond = cond / (np.linalg.norm(cond, axis=1, keepdims=True) + 1e-9)
        blocks.append(cond)
    big = np.concatenate(blocks, axis=0)
    emb = _tsne(big, perplexity=30, seed=seed)

    fig, ax = plt.subplots(figsize=(7.0, 5.4), dpi=120)
    style_ax(ax)
    cmap = plt.get_cmap("viridis")
    colors = [cmap(i / max(len(alpha_grid) - 1, 1))
              for i in range(len(alpha_grid))]
    for j, a in enumerate(alpha_grid):
        seg = emb[j * n:(j + 1) * n]
        ax.scatter(seg[:, 0], seg[:, 1], color=colors[j], s=7,
                   alpha=0.55, edgecolor="none",
                   label=fr"$\alpha={a}$", zorder=3)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("t-SNE of composite condition vectors "
                 r"$\mathbf{c}(\alpha)$",
                 fontsize=12, fontweight="bold", pad=8)
    ax.legend(frameon=False, fontsize=10, markerscale=2.5,
              loc="upper right")
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight",
                facecolor="white", pad_inches=0.18)
    fig.savefig(save_path.replace(".png", ".pdf"),
                bbox_inches="tight", facecolor="white", pad_inches=0.18)
    plt.close(fig)
    print(f"  saved: {save_path}")


def plot_adaptive_vs_fixed(h_int_n, h_bias_n, alpha_u, user_pop,
                           save_path, n_samples=1500, seed=42):
    n = min(n_samples, h_int_n.shape[0])
    rng = np.random.default_rng(seed)
    idx = rng.choice(h_int_n.shape[0], n, replace=False)
    a_int = h_int_n[idx]
    a_bias = h_bias_n[idx]
    a_u = alpha_u[idx][:, None]

    cond_adapt = a_u * a_int + (1.0 - a_u) * a_bias
    cond_adapt = cond_adapt / (np.linalg.norm(cond_adapt, axis=1,
                                              keepdims=True) + 1e-9)
    cond_fixed = 0.5 * a_int + 0.5 * a_bias
    cond_fixed = cond_fixed / (np.linalg.norm(cond_fixed, axis=1,
                                              keepdims=True) + 1e-9)

    combined = np.concatenate([cond_adapt, cond_fixed], axis=0)
    emb = _tsne(combined, perplexity=30, seed=seed)
    e_a, e_f = emb[:n], emb[n:]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=120)
    style_ax(axes[0])
    sc1 = axes[0].scatter(e_a[:, 0], e_a[:, 1], c=alpha_u[idx],
                          cmap="viridis", s=10, alpha=0.7,
                          edgecolor="none", zorder=3)
    axes[0].set_title("Adaptive condition\n"
                      r"(color = per-user $\alpha_u$)",
                      fontsize=11.5, fontweight="bold", pad=6)
    axes[0].set_xticks([]); axes[0].set_yticks([])
    cb1 = fig.colorbar(sc1, ax=axes[0], fraction=0.046, pad=0.04)
    cb1.set_label(r"$\alpha_u$", fontsize=9.5)

    style_ax(axes[1])
    sc2 = axes[1].scatter(e_f[:, 0], e_f[:, 1], c=user_pop[idx],
                          cmap="coolwarm", s=10, alpha=0.7,
                          edgecolor="none", zorder=3)
    axes[1].set_title(r"Fixed $\alpha=0.5$ condition" "\n"
                      "(color = user pop.)",
                      fontsize=11.5, fontweight="bold", pad=6)
    axes[1].set_xticks([]); axes[1].set_yticks([])
    cb2 = fig.colorbar(sc2, ax=axes[1], fraction=0.046, pad=0.04)
    cb2.set_label("user pop.", fontsize=9.5)

    fig.suptitle("Adaptive vs fixed composite condition",
                 fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight",
                facecolor="white", pad_inches=0.2)
    fig.savefig(save_path.replace(".png", ".pdf"),
                bbox_inches="tight", facecolor="white", pad_inches=0.2)
    plt.close(fig)
    print(f"  saved: {save_path}")


# ===========================================================================
# Main driver
# ===========================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True,
                        help="Path to dataset.pkl (consumed by "
                             "load_and_split_data).")
    parser.add_argument("--ckpt_path", required=True,
                        help="Trained AdaptiveAlphaCDDSRModel checkpoint "
                             "(.pth) — must come from train_variant_template "
                             "--variant adaptive_alpha.")
    parser.add_argument("--save_dir", required=True,
                        help="Directory to write PNG/PDF figures into.")
    parser.add_argument("--dataset_tag", default="dataset",
                        help="Tag appended to output filenames "
                             "(e.g. beauty, toys, baby).")
    parser.add_argument("--max_samples", type=int, default=3000,
                        help="Cap on number of test sequences to embed.")
    parser.add_argument("--no_tsne", action="store_true",
                        help="Skip t-SNE plots (faster, useful for sanity).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ---- load data + pop_map ------------------------------------------
    config = AdaptiveAlphaConfig()
    set_seed(config.seed)
    u_train, u_val, u_test, item_counts, pop_map = load_and_split_data(
        args.data_path, config)
    print(f"[data] num_items={config.num_items}, "
          f"|train|={len(u_train)}, |test|={len(u_test)}")

    train_loader = DataTrain(u_train, config).get_pytorch_dataloaders()
    test_loader  = DataTest(u_train, u_val, u_test,
                            config).get_pytorch_dataloaders()

    # ---- build & load model -------------------------------------------
    model = AdaptiveAlphaCDDSRModel(config.num_items, config).to(config.device)
    state = torch.load(args.ckpt_path, map_location=config.device)
    model.load_state_dict(state, strict=False)
    print(f"[ckpt] loaded {args.ckpt_path}")

    # `pop_lookup` and global stats live inside the model buffers.
    # `load_state_dict` may have repopulated them, but re-running is safe
    # and required if the checkpoint pre-dated the buffer registration.
    model.set_pop_map(pop_map)
    model.calibrate_seq_pop_statistics(train_loader, device=config.device)

    # ---- extract representations --------------------------------------
    h_int_n, h_bias_n, user_pop, _seq_pop, alpha_u = extract_representations(
        model, test_loader, pop_map, config.device,
        max_samples=args.max_samples)

    # ---- plots --------------------------------------------------------
    tag = args.dataset_tag
    print("\n>>> generating plots...")

    plot_similarity_hist(
        h_int_n, h_bias_n,
        os.path.join(args.save_dir, f"similarity_hist_{tag}.png"))

    plot_alpha_calibration(
        user_pop, alpha_u,
        os.path.join(args.save_dir, f"alpha_calibration_{tag}.png"),
        n_samples=args.max_samples)

    plot_alpha_distribution(
        user_pop, alpha_u,
        os.path.join(args.save_dir, f"adaptive_alpha_distribution_{tag}.png"),
        n_samples=args.max_samples)

    if not args.no_tsne:
        plot_tsne_disentangle(
            h_int_n, h_bias_n, user_pop,
            os.path.join(args.save_dir,
                         f"tsne_disentanglement_{tag}.png"),
            n_samples=min(2000, args.max_samples), seed=args.seed)
        plot_condition_shift(
            h_int_n, h_bias_n,
            os.path.join(args.save_dir,
                         f"condition_shift_tsne_{tag}.png"),
            n_samples=min(1500, args.max_samples), seed=args.seed)
        plot_adaptive_vs_fixed(
            h_int_n, h_bias_n, alpha_u, user_pop,
            os.path.join(args.save_dir,
                         f"adaptive_vs_fixed_condition_{tag}.png"),
            n_samples=min(1500, args.max_samples), seed=args.seed)
    else:
        print("[skip] t-SNE plots disabled (--no_tsne).")

    print("\n>>> visualization complete.")


if __name__ == "__main__":
    main()
