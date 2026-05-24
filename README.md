# CDDSR

Anonymous code release for the CIKM 2026 submission
**"Counterfactual Diffusion for Disentangled Sequential Recommendation"**.

This repository contains the reference implementation of CDDSR and its
adaptive-alpha variant, plus a DDIM sampler used in the sensitivity
analysis. It is provided for reviewing purposes only; identifying
information has been removed.

## Method Overview

CDDSR frames sequential recommendation as a **counterfactual denoising** problem. The core idea is to disentangle user representations into two orthogonal subspaces:

- **h_int (interest)** — captures genuine user preference.
- **h_bias (popularity bias)** — captures exposure to popular items.

A composite condition vector **c(α) = α · ĥ_int + (1 − α) · ĥ_bias** steers a diffusion model to generate item representations along the interest–bias spectrum. At inference time, a large α suppresses popularity bias and surfaces long-tail items, while a small α retains the bias signal for users who genuinely favor popular items.

### Adaptive Alpha (Sec. 3.6)

Instead of a fixed α for all users, the adaptive variant computes a **per-user α** from sequence-level popularity statistics:

```
user_avg_pop = mean(pop_map[item] for item in seq if item != 0)
z            = (user_avg_pop - global_mean) / global_std
α_u          = α_max − sigmoid(z) · (α_max − α_min)
```

- High-popularity user → low α → keep bias signal (the user genuinely likes popular items).
- Low-popularity user → high α → suppress bias, expose more long-tail items.

Training uses the **same per-sample adaptive α** as inference to avoid train–inference distribution shift.

### Three-Stage Training

| Stage | Epochs | Trainable Modules | Objective |
|-------|--------|-------------------|-----------|
| 1 — Pre-train | 0–149 | All | CE loss only (L_ce) |
| 2 — Warm-up | 150–249 | DiffusionHead, w_int, w_bias, pop_predictor | Diffusion + orthogonality + popularity (L_diff + L_orth + L_pop) |
| 3 — Joint | 250–349 | All (encoder lr=1e-5, others lr=1e-4) | Full objective (L_ce + L_diff + L_orth + L_pop) |

> Epoch ranges above are for the default baseline config; the adaptive-alpha variant uses the same three-stage schedule with slightly different epoch boundaries.

## Repository Layout

```
cddsr/
  common_cddsr.py          # Config (CDDSRConfig), Transformer encoder, diffusion head,
                            # CDDSRModel, data loaders, training-stage utils,
                            # evaluation metrics (HR / NDCG / ARP / Cov +
                            # head/mid/tail stratification), cosine noise schedule,
                            # IPW-weighted diffusion loss.
  adaptive_alpha.py         # Statistics-based per-user adaptive-alpha variant
                            # (Sec. 3.6 / Sec. 5.5 of the paper).
  ddim_sampler.py           # 20-step deterministic DDIM sampler (η=0) used
                            # for the inference-time sensitivity analysis.
  train_cddsr.py            # Single training entry point for both variants
                            # (--variant baseline | adaptive_alpha).
  visualize_adaptive_alpha.py  # Standalone visualization runner for the adaptive
                                # variant; produces six diagnostic plots (similarity
                                # histogram, t-SNE, α calibration, α distribution,
                                # condition shift, adaptive vs. fixed comparison).
```

## Setup

### Requirements

```bash
pip install -r requirements.txt
```

Key dependencies:

| Package | Version |
|---------|---------|
| Python | ≥ 3.10 |
| PyTorch | ≥ 2.0 |
| NumPy | — |
| scikit-learn | (for t-SNE in visualization) |
| SciPy | (for linear regression in visualization) |
| Matplotlib | (for visualization) |

Tested with a single GPU (≥ 12 GB VRAM) on all reported datasets.

## Data Format

Each dataset is a single `.pkl` file. The loader (`load_and_split_data`) supports several common layouts:

1. **`{'train': dict, 'val': dict, 'test': dict}`** — pre-split dicts mapping user IDs to item sequences.
2. **`{user_id: [item1, item2, ...]}`** — single dict; the last two items are used for validation and test respectively.
3. **`[train_dict, val_dict, test_dict]`** — list of three dicts.
4. **`[[user1_seq], [user2_seq], ...]`** — list of sequences; synthetic user IDs are assigned.

Internally, item IDs are re-mapped to the contiguous range `[1, num_items]` (0 is reserved for padding), and the leave-one-out protocol is applied: the second-to-last item for validation, the last item for test.

We use the standard [Amazon Beauty / Toys / Baby](https://nijianmo.github.io/amazon/index.html) five-core preprocessing.

## Training

Run all commands from the `cddsr/` directory.

Baseline (fixed-α) CDDSR:

```bash
cd cddsr
python train_cddsr.py \
    --variant baseline \
    --data_path /path/to/beauty.pkl \
    --save_path ../checkpoints/cddsr_beauty.pt
```

Adaptive-α variant:

```bash
cd cddsr
python train_cddsr.py \
    --variant adaptive_alpha \
    --data_path /path/to/beauty.pkl \
    --save_path ../checkpoints/cddsr_adaptive_beauty.pt
```

Add `--eval_with_ddim` to use the 20-step DDIM sampler for validation/test (the default uses the model's built-in DDPM sampler).

After training finishes, the entry point automatically loads the best-validation checkpoint and runs:

1. An **α sensitivity sweep** over `α ∈ {0.0, 0.1, ..., 1.0}`.
2. *(adaptive variant only)* A **per-user adaptive-α evaluation**.

## Evaluation Metrics

The summary table reports the following metrics for every K in `top_k_list` (default K = 5, 10, 20):

| Metric | Description |
|--------|-------------|
| HR@K | Hit Rate — fraction of test items appearing in top-K |
| NDCG@K | Normalized Discounted Cumulative Gain |
| ARP@K | Average Recommendation Popularity — lower is better for debiasing |
| Cov@K | Coverage — fraction of all items that appear in any top-K list |
| Tail-HR@K | HR@K computed only on tail items (bottom 50 % by interaction count) |
| Tail-NDCG@K | NDCG@K computed only on tail items |
| Head-HR@K / Mid-HR@K | HR@K on head (top 20 %) / mid popularity groups |

## Visualization (Adaptive-α Variant)

After training the adaptive-α model, run the diagnostic visualization script:

```bash
python visualize_adaptive_alpha.py \
    --data_path /path/to/beauty.pkl \
    --ckpt_path /path/to/best_adaptive_alpha.pth \
    --save_dir  /path/to/output_dir \
    --dataset_tag beauty \
    --max_samples 3000
```

### Arguments

| Flag | Default | Description |
|------|---------|-------------|
| `--data_path` | *(required)* | Path to dataset `.pkl` |
| `--ckpt_path` | *(required)* | Trained AdaptiveAlphaCDDSRModel checkpoint (`.pth`) |
| `--save_dir` | *(required)* | Output directory for PNG/PDF figures |
| `--dataset_tag` | `dataset` | Tag appended to output filenames (e.g. `beauty`, `toys`) |
| `--max_samples` | `3000` | Cap on number of test sequences to embed |
| `--no_tsne` | `False` | Skip t-SNE plots (faster, useful for sanity checks) |
| `--seed` | `42` | Random seed |

### Generated Plots

| # | Filename | Description |
|---|----------|-------------|
| 1 | `similarity_hist_{tag}.png` | cos(h_int, h_bias) histogram — disentanglement quality |
| 2 | `tsne_disentanglement_{tag}.png` | t-SNE of h_int vs h_bias, colored by user popularity |
| 3 | `alpha_calibration_{tag}.png` | Adaptive α vs user historical popularity (with linear fit) |
| 4 | `adaptive_alpha_distribution_{tag}.png` | α histogram + α-vs-pop scatter |
| 5 | `condition_shift_tsne_{tag}.png` | t-SNE of condition at α ∈ {0, 0.2, 0.5, 0.8, 1.0} |
| 6 | `adaptive_vs_fixed_condition_{tag}.png` | Adaptive condition vs fixed α = 0.5 |

All figures are saved in both PNG (300 dpi) and PDF formats, using the serif/pastel palette consistent with the paper figures.

## Key Hyperparameters

### CDDSRConfig (Baseline)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `hidden_dim` | 64 | Embedding / model dimension |
| `num_heads` | 4 | Transformer attention heads |
| `num_layers` | 2 | Transformer encoder layers |
| `dropout` | 0.3 | Dropout rate |
| `max_len` | 50 | Maximum sequence length |
| `batch_size` | 256 | Training batch size |
| `lr` | 1e-3 | Base learning rate |
| `timesteps` | 200 | Diffusion timesteps (T) |
| `p_uncond` | 0.1 | Probability of unconditional CFG dropout |
| `p_bias_drop` | 0.3 | Probability of bias-drop CFG |
| `guidance_scale` | 1.2 | Classifier-free guidance scale (s) |
| `lambda_ce` | 1.0 | CE loss weight (Stage 3) |
| `lambda_diff` | 1000.0 | Diffusion loss weight (Stage 2) |
| `lambda_diff_stage3` | 450.0 | Diffusion loss weight (Stage 3) |
| `lambda_orth` | 0.5 | Orthogonality loss weight |
| `lambda_pop` | 10.0 | Popularity alignment loss weight |
| `stage1_epochs` | 100 | Epochs for Stage 1 |
| `stage2_epochs` | 50 | Epochs for Stage 2 |
| `total_epochs` | 350 | Total training epochs |

### AdaptiveAlphaConfig (extends CDDSRConfig)

Overrides and additions:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `stage1_epochs` | 150 | Extended Stage 1 for adaptive variant |
| `stage2_epochs` | 100 | Extended Stage 2 for adaptive variant |
| `total_epochs` | 350 | Total training epochs |
| `adaptive_alpha_min` | 0.1 | Lower bound of adaptive α range |
| `adaptive_alpha_max` | 0.5 | Upper bound of adaptive α range |
| `use_adaptive_at_eval` | True | Use per-user adaptive α during evaluation |
| `train_alpha_mode` | `"adaptive"` | `"adaptive"` = same α as inference; `"random"` = uniform random α |

## DDIM Sampler

The 20-step deterministic DDIM sampler (`ddim_sampler.py`) can replace the default DDPM reverse process for faster and more deterministic inference. It is invoked via `--eval_with_ddim` during training/evaluation, or directly:

```python
from ddim_sampler import generate_ddim

gen_emb = generate_ddim(
    model, item_seq, betas, alphas_cumprod, config,
    alpha=0.5, ddim_steps=20, eta=0.0, guidance_scale=1.2,
)
```

Setting `eta=0` gives fully deterministic sampling, which reduces noise in the α-sensitivity analysis.

## Notes on Anonymity

- All author names, affiliations, and acknowledgments have been removed.
- The code makes no calls to internal services and uses only standard open-source dependencies (`torch`, `numpy`).
- Dataset paths must be supplied at the command line; no hard-coded paths are present.
