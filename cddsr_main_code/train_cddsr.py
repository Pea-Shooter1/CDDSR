"""
Training entry point for CDDSR.

Two variants are supported:
    --variant baseline         : Fixed-alpha CDDSR (the main model in the paper).
    --variant adaptive_alpha   : Statistics-based per-user adaptive alpha
                                 (Sec. 3.6 / Sec. 5.5 of the paper).

Both variants share the same three-stage schedule (encoder pre-training,
diffusion warm-up under a frozen encoder, joint fine-tuning) defined in
common_cddsr.set_stage_trainable.
"""

import argparse
import os

import torch
import torch.optim as optim

from adaptive_alpha import (
    AdaptiveAlphaCDDSRModel,
    AdaptiveAlphaConfig,
    adaptive_alpha_total_loss,
    log_adaptive_alpha_losses,
)
from common_cddsr import (
    CDDSRConfig,
    CDDSRModel,
    DataTest,
    DataTrain,
    DataVal,
    evaluate_metrics,
    get_cosine_schedule,
    load_and_split_data,
    set_seed,
    set_stage_trainable,
    target_pop_tensor,
)
from ddim_sampler import generate_ddim


def current_stage(epoch, config):
    if epoch < config.stage1_epochs:
        return 1, "Stage 1 (Pre-train)"
    if epoch < config.stage1_epochs + config.stage2_epochs:
        return 2, "Stage 2 (Warm-up)"
    return 3, "Stage 3 (Joint)"


def build_variant(variant, num_items):
    if variant == "baseline":
        config = CDDSRConfig()
        model = CDDSRModel(num_items, config)
        return model, config
    if variant == "adaptive_alpha":
        config = AdaptiveAlphaConfig()
        model = AdaptiveAlphaCDDSRModel(num_items, config)
        return model, config
    raise ValueError(f"Unknown variant: {variant}")


def rebuild_optimizer(model, config, stage):
    """Stage 3 uses differential learning rates for encoder vs. heads."""
    if stage == 3:
        encoder_ids = set(map(id, model.encoder.parameters()))
        base_params = [
            p for p in model.parameters() if id(p) not in encoder_ids and p.requires_grad
        ]
        return optim.Adam(
            [
                {
                    "params": filter(lambda p: p.requires_grad, model.encoder.parameters()),
                    "lr": 1e-5,
                },
                {"params": base_params, "lr": 1e-4},
            ],
            weight_decay=config.weight_decay,
        )
    return optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )


def compute_total_loss(variant, raw_losses, config, stage):
    if variant == "baseline":
        l_ce, l_diff, l_orth, l_pop = raw_losses
        if stage == 1:
            return l_ce, {"ce": l_ce.item(), "diff": l_diff.item()}
        if stage == 2:
            loss = (
                config.lambda_diff * l_diff
                + config.lambda_orth * l_orth
                + config.lambda_pop * l_pop
            )
            return loss, {"ce": l_ce.item(), "diff": l_diff.item()}
        loss = (
            config.lambda_ce * l_ce
            + config.lambda_diff_stage3 * l_diff
            + config.lambda_orth * l_orth
            + config.lambda_pop * l_pop
        )
        return loss, {"ce": l_ce.item(), "diff": l_diff.item()}

    if variant == "adaptive_alpha":
        return (
            adaptive_alpha_total_loss(raw_losses, config, stage),
            log_adaptive_alpha_losses(raw_losses),
        )

    raise ValueError(f"Unknown variant: {variant}")


def evaluate_with_optional_ddim(
    model,
    loader,
    betas,
    alphas_cumprod,
    item_counts,
    config,
    use_ddim=False,
    alpha=0.5,
    return_all=False,
):
    """Evaluate with either the default DDPM sampler or DDIM (20 steps)."""
    if not use_ddim:
        res = evaluate_metrics(
            model, loader, betas, alphas_cumprod, item_counts, config, alpha=alpha
        )
        return res if return_all else res.get(10)

    original_generate = model.generate

    def generate_proxy(seq, betas_, alphas_cumprod_, guidance_scale, alpha=alpha):
        return generate_ddim(
            model,
            seq,
            betas_,
            alphas_cumprod_,
            config,
            alpha=alpha,
            ddim_steps=20,
            eta=0.0,
            guidance_scale=guidance_scale,
        )

    model.generate = generate_proxy
    try:
        res = evaluate_metrics(
            model, loader, betas, alphas_cumprod, item_counts, config, alpha=alpha
        )
        return res if return_all else res.get(10)
    finally:
        model.generate = original_generate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant",
        choices=["baseline", "adaptive_alpha"],
        default="baseline",
        help="baseline = fixed-alpha CDDSR; adaptive_alpha = statistics-based per-user alpha.",
    )
    parser.add_argument(
        "--data_path",
        required=True,
        help="Path to a .pkl file (Amazon Beauty / Toys / Baby; see data/README).",
    )
    parser.add_argument(
        "--save_path",
        required=True,
        help="Path to save the best-validation checkpoint.",
    )
    parser.add_argument(
        "--eval_with_ddim",
        action="store_true",
        help="Use DDIM (20 steps) for validation/test sampling.",
    )
    args = parser.parse_args()

    # Load data once with a baseline config to fill num_items, then build variant.
    data_config = CDDSRConfig()
    set_seed(data_config.seed)
    u_train, u_val, u_test, item_counts, pop_map = load_and_split_data(
        args.data_path, data_config
    )

    model, config = build_variant(args.variant, data_config.num_items)
    config.num_items = data_config.num_items
    set_seed(config.seed)

    train_loader = DataTrain(u_train, config).get_pytorch_dataloaders()
    val_loader = DataVal(u_train, u_val, config).get_pytorch_dataloaders()
    test_loader = DataTest(u_train, u_val, u_test, config).get_pytorch_dataloaders()

    model = model.to(config.device)

    # Adaptive-alpha needs a per-item popularity lookup and global statistics
    # of average sequence popularity for z-score normalization. These are
    # computed once before training so that Stages 2/3 see the same alpha
    # distribution as inference.
    if args.variant == "adaptive_alpha":
        model.set_pop_map(pop_map)
        model.calibrate_seq_pop_statistics(train_loader, device=config.device)

    betas = get_cosine_schedule(config.timesteps).to(config.device)
    alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)

    optimizer = None
    scheduler = None
    active_stage = None
    best_hr = -1.0

    save_dir = os.path.dirname(args.save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    for epoch in range(config.total_epochs):
        stage, stage_name = current_stage(epoch, config)
        if stage != active_stage:
            active_stage = stage
            set_stage_trainable(model, stage)
            optimizer = rebuild_optimizer(model, config, stage)
            remaining = config.total_epochs - epoch
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=remaining, eta_min=1e-6
            )
            print(f"\n>>> ENTERING {stage_name} <<<")

        model.train()
        logs = {}
        batches = 0
        for seq, target in train_loader:
            if seq.size(0) == 0:
                continue
            seq = seq.to(config.device)
            target = target.to(config.device)
            target_pop = target_pop_tensor(target, pop_map, config.device)
            t = torch.randint(0, config.timesteps, (seq.size(0),), device=config.device)

            raw_losses = model(seq, target, t, betas, alphas_cumprod, target_pop)
            loss, batch_logs = compute_total_loss(
                args.variant, raw_losses, config, stage
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            for key, value in batch_logs.items():
                logs[key] = logs.get(key, 0.0) + float(value)
            batches += 1

        scheduler.step()

        if (epoch + 1) % 20 == 0:
            avg_logs = {key: value / max(batches, 1) for key, value in logs.items()}
            print(f"Epoch {epoch + 1} [{stage_name}] {avg_logs}")

        if (epoch + 1) % 10 == 0:
            res = evaluate_with_optional_ddim(
                model,
                val_loader,
                betas,
                alphas_cumprod,
                item_counts,
                config,
                use_ddim=args.eval_with_ddim,
            )
            if res and res["hr"] > best_hr:
                best_hr = res["hr"]
                torch.save(model.state_dict(), args.save_path)
                print(f"New best HR@10={best_hr:.4f}; saved to {args.save_path}")

    # ----------------------------------------------------------------
    # Final test: load the best checkpoint, run alpha sensitivity sweep,
    # and (for the adaptive variant) the per-user adaptive evaluation.
    # ----------------------------------------------------------------
    all_results = {}
    if os.path.exists(args.save_path):
        model.load_state_dict(torch.load(args.save_path, map_location=config.device))
        print(f"\n>>> Loaded best model from {args.save_path} for FINAL TEST")

        # load_state_dict overwrites buffers, so re-set pop_map / stats.
        if args.variant == "adaptive_alpha":
            model.set_pop_map(pop_map)
            model.calibrate_seq_pop_statistics(train_loader, device=config.device)

        alpha_list = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        for alpha in alpha_list:
            res_all_k = evaluate_with_optional_ddim(
                model,
                test_loader,
                betas,
                alphas_cumprod,
                item_counts,
                config,
                use_ddim=args.eval_with_ddim,
                alpha=alpha,
                return_all=True,
            )
            all_results[f"alpha={alpha:.2f}"] = res_all_k

        if args.variant == "adaptive_alpha":
            print("\n>>> Running adaptive-alpha inference ...")
            config.use_adaptive_at_eval = True
            res_adaptive = evaluate_with_optional_ddim(
                model,
                test_loader,
                betas,
                alphas_cumprod,
                item_counts,
                config,
                use_ddim=args.eval_with_ddim,
                alpha=1.0,  # not used; model takes the adaptive branch
                return_all=True,
            )
            config.use_adaptive_at_eval = False
            all_results["Adaptive"] = res_adaptive
    else:
        print(f"[WARN] save_path not found: {args.save_path}; skipping final test.")

    # ----------------------------------------------------------------
    # Summary table
    # ----------------------------------------------------------------
    print("\n" + "=" * 220)
    print("Sensitivity Analysis Summary")
    print("=" * 220)

    header = f"{'Variant':<14} | "
    for k in config.top_k_list:
        header += (
            f"HR@{k:<2}  | NDCG@{k:<2} | ARP@{k:<2}  | Cov@{k:<2}  | "
            f"Tail-HR@{k:<2} | Tail-NDCG@{k:<2} | "
        )
    print(header)
    print("-" * len(header))

    for name, res in all_results.items():
        row = f"{name:<14} | "
        if res is None:
            for _ in config.top_k_list:
                row += f"{'N/A':<6} | {'N/A':<6} | {'N/A':<7} | {'N/A':<6} | {'N/A':<10} | {'N/A':<12} | "
        else:
            for k in config.top_k_list:
                if k not in res:
                    row += f"{'N/A':<6} | {'N/A':<6} | {'N/A':<7} | {'N/A':<6} | {'N/A':<10} | {'N/A':<12} | "
                    continue
                r = res[k]
                row += (
                    f"{r['hr']:.4f} | {r['ndcg']:.4f} | "
                    f"{r['arp']:<7.2f} | {r['cov']:.4f} | "
                    f"{r['hr_tail']:.4f}     | {r['ndcg_tail']:.4f}       | "
                )
        print(row)
    print("=" * 220)


if __name__ == "__main__":
    main()
