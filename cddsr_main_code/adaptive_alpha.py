"""
Adaptive Alpha variant for CDDSR (statistics-based).

Training and inference use the SAME adaptive-alpha logic, so the diffusion
network is trained under the same per-sample alpha distribution it sees at
test time. This avoids a train--inference distribution shift.

Logic:
    user_avg_pop = mean(pop_map[item] for item in seq if item != 0)
    z            = (user_avg_pop - global_mean) / global_std
    alpha        = alpha_max - sigmoid(z) * (alpha_max - alpha_min)

    High-pop user -> low alpha  -> keep bias signal (the user genuinely
                                   likes popular items).
    Low-pop user  -> high alpha -> suppress bias, expose more long-tail
                                   items.

Training: per-sample adaptive alpha (same formula as inference).
Inference: per-sample adaptive alpha (identical).
"""

import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from common_cddsr import (
    CDDSRConfig,
    CDDSRModel,
    DiffusionHead,
    SinusoidalPositionEmbeddings,
    TransformerEncoder,
)


# ==========================================
# Config
# ==========================================
class AdaptiveAlphaConfig(CDDSRConfig):
    """CDDSR config with statistics-based adaptive alpha."""

    def __init__(self):
        super().__init__()
        # --- CDDSR-Aligned Hyperparams ---
        self.dropout = 0.3
        self.lambda_orth = 0.5
        self.lambda_pop = 10.0
        self.lambda_diff = 1000.0
        self.lambda_diff_stage3 = 450.0
        self.lambda_ce = 1.0
        self.stage1_epochs = 150
        self.stage2_epochs = 100
        self.total_epochs = 350
        self.p_uncond = 0.1
        self.p_bias_drop = 0.3
        self.guidance_scale = 1.2

        # --- Adaptive Alpha Params ---
        self.adaptive_alpha_min = 0.1
        self.adaptive_alpha_max = 0.5
        self.use_adaptive_at_eval = True

        # Training alpha mode:
        # 'adaptive' = use same per-sample alpha as inference (recommended)
        # 'random'   = uniform random alpha per sample (alternative)
        self.train_alpha_mode = "adaptive"


# ==========================================
# Model
# ==========================================
class AdaptiveAlphaCDDSRModel(nn.Module):
    """
    CDDSRModel with statistics-based adaptive alpha.

    Training uses the SAME per-sample adaptive alpha as inference, so the
    diffusion network learns to denoise under the actual alpha distribution
    it will encounter at test time. pop_predictor is kept for h_bias
    regularization (loss_pop).
    """

    def __init__(self, num_items, config):
        super().__init__()
        self.config = config
        self.encoder = TransformerEncoder(num_items, config)
        self.diffusion = DiffusionHead(config.hidden_dim)

        self.w_int = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim, bias=False),
            nn.LayerNorm(config.hidden_dim),
        )
        self.w_bias = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim, bias=False),
            nn.LayerNorm(config.hidden_dim),
        )

        # pop_predictor: only for training regularization (loss_pop)
        self.pop_predictor = nn.Sequential(
            nn.Linear(config.hidden_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

        # Global pop statistics for z-score normalization
        self.register_buffer("seq_pop_global_mean", torch.tensor(0.5))
        self.register_buffer("seq_pop_global_std", torch.tensor(0.1))

        # pop_map as a tensor for fast GPU lookup
        # Index 0 = padding, indices 1..num_items = item pop values
        self.register_buffer("pop_lookup", torch.zeros(num_items + 1))

        self._pop_map_set = False

    # ------------------------------------------
    # Setup: must be called before training/evaluation
    # ------------------------------------------
    def set_pop_map(self, pop_map: dict):
        """
        Store pop_map as a lookup tensor.

        Args:
            pop_map: dict {item_id: popularity_score} where scores are in [0, 1]
        """
        for item_id, pop_val in pop_map.items():
            if 0 <= item_id < self.pop_lookup.size(0):
                self.pop_lookup[item_id] = pop_val
        self._pop_map_set = True

    def calibrate_seq_pop_statistics(self, dataloader, device=None):
        """
        Compute global mean/std of per-sequence average popularity.
        Must be called BEFORE training Stage 2/3 and before evaluation.
        Run once over the training dataloader.
        """
        if device is None:
            device = next(self.parameters()).device

        all_seq_pops = []
        for seq, _ in dataloader:
            seq = seq.to(device)
            seq_pops = self._compute_seq_avg_pop(seq)  # [B]
            all_seq_pops.append(seq_pops)

        all_seq_pops = torch.cat(all_seq_pops, dim=0)
        self.seq_pop_global_mean = all_seq_pops.mean()
        self.seq_pop_global_std = all_seq_pops.std().clamp_min(1e-5)

        print(
            f"[Calibration] seq_avg_pop global stats: "
            f"mean={self.seq_pop_global_mean.item():.4f}, "
            f"std={self.seq_pop_global_std.item():.4f}, "
            f"n_samples={all_seq_pops.size(0)}"
        )

    def _compute_seq_avg_pop(self, item_seq):
        """
        Compute average popularity for each sequence in the batch.

        Args:
            item_seq: [B, L] tensor of item ids (0 = padding)

        Returns:
            [B] tensor of average popularity per sequence
        """
        pop_values = self.pop_lookup[item_seq]  # [B, L]
        mask = (item_seq != 0).float()  # [B, L]
        seq_lengths = mask.sum(dim=1).clamp_min(1.0)  # [B]
        avg_pop = (pop_values * mask).sum(dim=1) / seq_lengths  # [B]
        return avg_pop

    def _compute_adaptive_alpha(self, item_seq):
        """
        Compute per-sample adaptive alpha from sequence popularity statistics.

        High pop user -> low alpha (user likes popular items, keep bias)
        Low pop user  -> high alpha (user prefers niche, suppress bias)

        Args:
            item_seq: [B, L] tensor of item ids

        Returns:
            [B] tensor of alpha values in [alpha_min, alpha_max]
        """
        seq_avg_pop = self._compute_seq_avg_pop(item_seq)  # [B]

        # Z-score normalization
        z = (seq_avg_pop - self.seq_pop_global_mean) / self.seq_pop_global_std
        norm_pop = torch.sigmoid(z)  # [0, 1], higher = more popular user

        # Map: high pop -> low alpha, low pop -> high alpha
        alpha_min = self.config.adaptive_alpha_min
        alpha_max = self.config.adaptive_alpha_max
        adaptive_alpha = alpha_max - norm_pop * (alpha_max - alpha_min)  # [B]

        return adaptive_alpha

    # ------------------------------------------
    # Core methods
    # ------------------------------------------
    @staticmethod
    def make_condition(h_int, h_bias, alpha=1.0):
        """
        Backward-compatible interface for external callers (e.g. ddim_sampler).
        Returns (cond, h_int_n, h_bias_n) tuple.
        """
        h_int_n = F.normalize(h_int, p=2, dim=-1)
        h_bias_n = F.normalize(h_bias, p=2, dim=-1)
        cond = alpha * h_int_n + (1.0 - alpha) * h_bias_n
        cond = F.normalize(cond, p=2, dim=-1)
        return cond, h_int_n, h_bias_n

    @staticmethod
    def make_condition_fixed(h_int_n, h_bias_n, alpha=1.0):
        """Make condition with a fixed scalar alpha (for fallback/eval without adaptive)."""
        cond = alpha * h_int_n + (1.0 - alpha) * h_bias_n
        cond = F.normalize(cond, p=2, dim=-1)
        return cond

    def make_condition_adaptive(self, h_int_n, h_bias_n, item_seq):
        """
        Make condition with per-sample adaptive alpha derived from sequence stats.

        Args:
            h_int_n: [B, D] normalized interest representation
            h_bias_n: [B, D] normalized bias representation
            item_seq: [B, L] input sequence (for computing per-user pop stats)

        Returns:
            cond: [B, D] normalized composite condition
            adaptive_alpha: [B] the alpha used per sample
        """
        adaptive_alpha = self._compute_adaptive_alpha(item_seq)  # [B]
        alpha_expand = adaptive_alpha.unsqueeze(-1)  # [B, 1]
        cond = alpha_expand * h_int_n + (1.0 - alpha_expand) * h_bias_n
        cond = F.normalize(cond, p=2, dim=-1)
        return cond, adaptive_alpha

    def forward(self, item_seq, target_item, t, betas, alphas_cumprod, target_pop):
        """
        Training forward pass.

        The condition is built from per-sample adaptive alpha (same logic
        as inference); CFG dropout is then applied on top.

        Returns: (l_ce, l_diff, l_orth, l_pop)
        """
        if item_seq.size(0) == 0:
            z = torch.tensor(0.0, device=item_seq.device)
            return z, z, z, z

        B = item_seq.size(0)
        device = item_seq.device

        h_raw = self.encoder(item_seq)
        h_int = self.w_int(h_raw)
        h_bias = self.w_bias(h_raw)

        # --- Normalized representations ---
        h_int_n = F.normalize(h_int, p=2, dim=-1)
        h_bias_n = F.normalize(h_bias, p=2, dim=-1)

        # --- Orthogonality loss ---
        loss_orth = torch.mean(torch.sum(h_int_n * h_bias_n, dim=-1).pow(2))

        # --- Popularity alignment loss ---
        pred_pop = self.pop_predictor(h_bias)
        loss_pop = F.mse_loss(pred_pop, target_pop)

        # --- IPW weights ---
        pop_val = target_pop.squeeze()
        propensity = pop_val + 0.05
        sample_weights = 1.0 / propensity
        sample_weights = sample_weights / sample_weights.mean()
        sample_weights = torch.clamp(sample_weights, min=0.1, max=5.0)

        # --- Condition construction (SAME as inference) ---
        train_mode = getattr(self.config, "train_alpha_mode", "adaptive")

        if train_mode == "adaptive" and self._pop_map_set:
            # Per-sample adaptive alpha from sequence statistics
            condition, _ = self.make_condition_adaptive(h_int_n, h_bias_n, item_seq)
        elif train_mode == "random":
            # Random alpha per sample (alternative training strategy)
            rand_alpha = (
                torch.rand(B, 1, device=device)
                * (self.config.adaptive_alpha_max - self.config.adaptive_alpha_min)
                + self.config.adaptive_alpha_min
            )
            condition = rand_alpha * h_int_n + (1.0 - rand_alpha) * h_bias_n
            condition = F.normalize(condition, p=2, dim=-1)
        else:
            # Fallback: fixed alpha=0.5 (used in Stage 1 before pop_map is set)
            condition = self.make_condition_fixed(h_int_n, h_bias_n, alpha=0.5)

        # --- CFG dropout (applied AFTER condition construction) ---
        if self.training:
            rand_mask = torch.rand(B, device=device)

            # Unconditional: replace condition with zeros
            mask_uncond = rand_mask < self.config.p_uncond
            condition = torch.where(
                mask_uncond.unsqueeze(-1), torch.zeros_like(condition), condition
            )

            # Bias-drop: replace condition with interest-only (alpha=1)
            mask_bias_drop = (rand_mask >= self.config.p_uncond) & (
                rand_mask < (self.config.p_uncond + self.config.p_bias_drop)
            )
            cond_int_only = F.normalize(h_int_n, p=2, dim=-1)
            condition = torch.where(
                mask_bias_drop.unsqueeze(-1), cond_int_only, condition
            )

        # --- Diffusion loss ---
        x_0 = self.encoder.item_emb(target_item).squeeze(1).detach()
        x_0 = F.normalize(x_0, p=2, dim=-1)
        noise = torch.randn_like(x_0)
        alpha_bar = alphas_cumprod[t][:, None]
        x_t = torch.sqrt(alpha_bar) * x_0 + torch.sqrt(1 - alpha_bar) * noise

        pred_x0 = self.diffusion(x_t, t, condition)
        loss_diff_raw = F.mse_loss(pred_x0, x_0, reduction="none").mean(dim=-1)
        loss_diff = (loss_diff_raw * sample_weights).mean()

        # --- CE loss ---
        logits = torch.matmul(h_raw, self.encoder.item_emb.weight.T)
        loss_ce = F.cross_entropy(logits, target_item.squeeze(1))

        return loss_ce, loss_diff, loss_orth, loss_pop

    @torch.no_grad()
    def generate(
        self,
        item_seq,
        betas,
        alphas_cumprod,
        guidance_scale,
        alpha=1.0,
        use_adaptive=False,
    ):
        """
        Generation with statistics-based adaptive alpha.

        Args:
            item_seq: [B, L] input sequences
            betas: [T] noise schedule
            alphas_cumprod: [T] cumulative product of (1-beta)
            guidance_scale: CFG scale (s > 1)
            alpha: fixed alpha fallback (used if use_adaptive=False and config says no adaptive)
            use_adaptive: override to force adaptive mode

        Returns:
            [B, D] generated item representations
        """
        if item_seq.size(0) == 0:
            return torch.empty(0, self.config.hidden_dim, device=item_seq.device)

        B = item_seq.size(0)
        H = self.config.hidden_dim
        device = item_seq.device

        h_raw = self.encoder(item_seq)
        h_int = self.w_int(h_raw)
        h_bias = self.w_bias(h_raw)

        h_int_n = F.normalize(h_int, p=2, dim=-1)
        h_bias_n = F.normalize(h_bias, p=2, dim=-1)

        # Determine whether to use adaptive alpha
        adaptive = use_adaptive or getattr(self.config, "use_adaptive_at_eval", False)

        if adaptive and self._pop_map_set:
            # Per-sample adaptive alpha (same logic as training)
            cond_cf, adaptive_alpha = self.make_condition_adaptive(
                h_int_n, h_bias_n, item_seq
            )

            if random.random() < 0.01:
                print(
                    f"[Adaptive] alpha mean={adaptive_alpha.mean().item():.4f}, "
                    f"min={adaptive_alpha.min().item():.4f}, "
                    f"max={adaptive_alpha.max().item():.4f}"
                )
        else:
            # Fixed alpha fallback
            cond_cf = self.make_condition_fixed(h_int_n, h_bias_n, alpha=alpha)

        cond_uncond = torch.zeros_like(cond_cf)

        # --- DDIM sampling (5 steps) ---
        # Build sub-step schedule
        num_inference_steps = 20
        step_indices = torch.linspace(
            0, self.config.timesteps - 1, num_inference_steps, dtype=torch.long, device=device
        )

        # Start from pure noise
        x = torch.randn(B, H, device=device)

        for i in range(num_inference_steps - 1, -1, -1):
            t_idx = step_indices[i]
            t = torch.full((B,), t_idx.item(), device=device, dtype=torch.long)

            # CFG: predict with condition and without condition
            x_in = torch.cat([x, x])
            t_in = torch.cat([t, t])
            c_in = torch.cat([cond_cf, cond_uncond])
            pred_all = self.diffusion(x_in, t_in, c_in)
            pred_cond, pred_uncond = pred_all.chunk(2)

            # CFG combination
            pred_x0 = pred_uncond + guidance_scale * (pred_cond - pred_uncond)

            # DDIM deterministic step
            alpha_bar_t = alphas_cumprod[t_idx]

            if i > 0:
                t_prev_idx = step_indices[i - 1]
                alpha_bar_t_prev = alphas_cumprod[t_prev_idx]
            else:
                alpha_bar_t_prev = torch.tensor(1.0, device=device)

            # DDIM update: x_{t-1} = sqrt(alpha_bar_prev) * pred_x0
            #              + sqrt(1 - alpha_bar_prev) * direction
            # direction = (x_t - sqrt(alpha_bar_t) * pred_x0) / sqrt(1 - alpha_bar_t)
            if i > 0:
                direction = (x - torch.sqrt(alpha_bar_t) * pred_x0) / torch.sqrt(
                    1 - alpha_bar_t
                ).clamp_min(1e-8)
                x = (
                    torch.sqrt(alpha_bar_t_prev) * pred_x0
                    + torch.sqrt(1 - alpha_bar_t_prev) * direction
                )
            else:
                # Final step: just use pred_x0
                x = pred_x0

        return x


# ==========================================
# Loss computation (for train_variant_template)
# ==========================================
def adaptive_alpha_total_loss(raw_losses, config, stage):
    """Compute total loss for adaptive_alpha variant."""
    l_ce, l_diff, l_orth, l_pop = raw_losses
    if stage == 1:
        return l_ce
    if stage == 2:
        return (
            config.lambda_diff * l_diff
            + config.lambda_orth * l_orth
            + config.lambda_pop * l_pop
        )
    return (
        config.lambda_ce * l_ce
        + config.lambda_diff_stage3 * l_diff
        + config.lambda_orth * l_orth
        + config.lambda_pop * l_pop
    )


def log_adaptive_alpha_losses(raw_losses):
    """Return dict of loss values for logging."""
    l_ce, l_diff, l_orth, l_pop = raw_losses
    return {
        "ce": l_ce.item(),
        "diff": l_diff.item(),
        "orth": l_orth.item(),
        "pop": l_pop.item(),
    }