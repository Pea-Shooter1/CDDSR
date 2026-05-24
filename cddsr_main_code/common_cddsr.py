import math
import os
import pickle
import random
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data as data_utils


@dataclass
class CDDSRConfig:
    seed: int = 5525

    # Data
    max_len: int = 50
    min_count: int = 0

    # Model
    hidden_dim: int = 64
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.3

    # Training
    batch_size: int = 256
    lr: float = 1e-3
    total_epochs: int = 350
    stage1_epochs: int = 100
    stage2_epochs: int = 50
    weight_decay: float = 1e-4

    # Diffusion
    timesteps: int = 200
    p_uncond: float = 0.1
    p_bias_drop: float = 0.3
    guidance_scale: float = 1.2

    # Loss weights
    lambda_ce: float = 1.0
    lambda_diff: float = 1000.0
    lambda_diff_stage3: float = 450.0
    lambda_orth: float = 0.5
    lambda_pop: float = 10.0

    # Eval
    top_k_list: List[int] = field(default_factory=lambda: [5, 10, 20])
    num_items: int = 0
    device: torch.device = field(
        default_factory=lambda: torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    )

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TrainDataset(data_utils.Dataset):
    def __init__(self, id2seq: Dict[int, List[int]], max_len: int):
        self.id2seq = id2seq
        self.max_len = max_len
        self.valid_indices = [idx for idx, seq in self.id2seq.items() if len(seq) >= 2]

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, index):
        real_idx = self.valid_indices[index]
        seq = self.id2seq[real_idx]
        labels = [seq[-1]]
        tokens = seq[:-1][-self.max_len :]
        tokens = [0] * (self.max_len - len(tokens)) + tokens
        return torch.LongTensor(tokens), torch.LongTensor(labels)


class ValDataset(data_utils.Dataset):
    def __init__(self, u2seq, u2answer, max_len):
        self.u2seq = u2seq
        self.u2answer = u2answer
        self.users = [
            u
            for u in sorted(u2seq.keys())
            if len(u2seq[u]) > 0 and len(u2answer.get(u, [])) > 0
        ]
        self.max_len = max_len

    def __len__(self):
        return len(self.users)

    def __getitem__(self, index):
        user = self.users[index]
        seq = self.u2seq[user]
        answer = self.u2answer[user]
        if not isinstance(answer, list):
            answer = [answer]
        answer = answer[:1]
        seq = seq[-self.max_len :]
        seq = [0] * (self.max_len - len(seq)) + seq
        return torch.LongTensor(seq), torch.LongTensor(answer)


class TestDataset(data_utils.Dataset):
    def __init__(self, u2seq, u2_seq_add, u2answer, max_len):
        self.u2seq = u2seq
        self.u2seq_add = u2_seq_add
        self.u2answer = u2answer
        self.users = [
            u
            for u in sorted(u2seq.keys())
            if len(u2seq[u]) > 0
            and len(u2answer.get(u, [])) > 0
            and len(u2_seq_add.get(u, [])) > 0
        ]
        self.max_len = max_len

    def __len__(self):
        return len(self.users)

    def __getitem__(self, index):
        user = self.users[index]
        seq = self.u2seq[user] + self.u2seq_add[user]
        answer = self.u2answer[user]
        if not isinstance(answer, list):
            answer = [answer]
        answer = answer[:1]
        seq = seq[-self.max_len :]
        seq = [0] * (self.max_len - len(seq)) + seq
        return torch.LongTensor(seq), torch.LongTensor(answer)


def custom_collate_fn(batch, max_len: int):
    seqs = [s for s, t in batch if s.dim() == 1 and len(s) == max_len]
    targets = [t for s, t in batch if t.dim() == 1 and len(t) == 1]
    seqs_t = torch.stack(seqs, 0) if seqs else torch.empty(0, max_len, dtype=torch.long)
    targets_t = torch.stack(targets, 0) if targets else torch.empty(0, 1, dtype=torch.long)
    return seqs_t, targets_t


class DataTrain:
    def __init__(self, data_train, config: CDDSRConfig):
        self.u2seq = data_train
        self.max_len = config.max_len
        self.batch_size = config.batch_size
        self.split_onebyone()

    def split_onebyone(self):
        self.id_seq = {}
        idx = 0
        for _, seq_temp in self.u2seq.items():
            if len(seq_temp) < 2:
                continue
            for start in range(len(seq_temp) - 1):
                self.id_seq[idx] = seq_temp[: start + 2]
                idx += 1

    def get_pytorch_dataloaders(self):
        return data_utils.DataLoader(
            TrainDataset(self.id_seq, self.max_len),
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=lambda batch: custom_collate_fn(batch, self.max_len),
        )


class DataVal:
    def __init__(self, data_train, data_val, config: CDDSRConfig):
        self.u2seq = data_train
        self.u2answer = data_val
        self.max_len = config.max_len
        self.batch_size = config.batch_size

    def get_pytorch_dataloaders(self):
        return data_utils.DataLoader(
            ValDataset(self.u2seq, self.u2answer, self.max_len),
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=lambda batch: custom_collate_fn(batch, self.max_len),
        )


class DataTest:
    def __init__(self, data_train, data_val, data_test, config: CDDSRConfig):
        self.u2seq = data_train
        self.u2seq_add = data_val
        self.u2answer = data_test
        self.max_len = config.max_len
        self.batch_size = config.batch_size

    def get_pytorch_dataloaders(self):
        return data_utils.DataLoader(
            TestDataset(self.u2seq, self.u2seq_add, self.u2answer, self.max_len),
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=lambda batch: custom_collate_fn(batch, self.max_len),
        )

# Robust loader: supports several common pkl layouts for sequential
# recommendation datasets, then re-maps item ids to the contiguous range
# [1, num_items] (0 reserved for padding).
def load_and_split_data(filepath: str, config: CDDSRConfig):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found at {filepath}")

    with open(filepath, "rb") as f:
        dataset = pickle.load(f)

    raw_train, raw_val, raw_test = {}, {}, {}

    # ---------------------------------------------------------
    # Robust parsing: accepts multiple pkl layouts.
    # ---------------------------------------------------------
    if isinstance(dataset, dict):
        if "train" in dataset:
            # Layout 1: {'train': ..., 'val'/'valid': ..., 'test': ...}
            train_part = dataset["train"]
            val_part = dataset.get("val", dataset.get("valid", {}))
            test_part = dataset["test"]

            if isinstance(train_part, list):
                # list-of-sequences: assign synthetic user ids 1..N
                for i, seq in enumerate(train_part):
                    raw_train[i + 1] = seq
                for i, seq in enumerate(val_part):
                    raw_val[i + 1] = seq
                for i, seq in enumerate(test_part):
                    raw_test[i + 1] = seq
            elif isinstance(train_part, dict):
                raw_train, raw_val, raw_test = train_part, val_part, test_part
            else:
                raise ValueError("Unrecognized type for dataset['train']")
        else:
            # Layout 2: {user_id: [item1, item2, ...]}; split per-user.
            for user, seq in dataset.items():
                if len(seq) < 3:
                    continue
                raw_train[user] = seq[:-2]
                raw_val[user] = [seq[-2]]
                raw_test[user] = [seq[-1]]

    elif isinstance(dataset, list):
        # Layout 3: [train_dict, val_dict, test_dict]
        if isinstance(dataset[0], dict):
            raw_train, raw_val, raw_test = dataset[0], dataset[1], dataset[2]
        # Layout 4: [[user1_seq], [user2_seq], ...]
        elif isinstance(dataset[0], list):
            for u, seq in enumerate(dataset):
                if len(seq) < 3:
                    continue
                raw_train[u + 1] = seq[:-2]
                raw_val[u + 1] = [seq[-2]]
                raw_test[u + 1] = [seq[-1]]
    else:
        raise ValueError("Unsupported dataset format in pkl file.")

    # ---------------------------------------------------------
    # Cleaning, contiguous re-indexing, and popularity computation.
    # ---------------------------------------------------------
    item_map = {}
    next_id = 1
    for seq in raw_train.values():
        for item in seq:
            if item not in item_map:
                item_map[item] = next_id
                next_id += 1

    def convert(seq):
        return [item_map[item] for item in seq if item in item_map]

    u_train = {u: convert(seq) for u, seq in raw_train.items()}
    u_val = {u: convert(seq if isinstance(seq, list) else [seq]) for u, seq in raw_val.items()}
    u_test = {u: convert(seq if isinstance(seq, list) else [seq]) for u, seq in raw_test.items()}

    final_users = set(u_train.keys())
    u_val = {u: v for u, v in u_val.items() if u in final_users and len(v) > 0}
    u_test = {u: v for u, v in u_test.items() if u in final_users and len(v) > 0}
    u_train = {u: v for u, v in u_train.items() if len(v) >= 2}

    item_counts = {}
    for seq in u_train.values():
        for item in seq:
            item_counts[item] = item_counts.get(item, 0) + 1

    max_count = max(item_counts.values()) if item_counts else 1
    pop_map = {
        item: math.log10(item_counts.get(item, 0) + 1) / math.log10(max_count + 1)
        for item in range(1, next_id)
    }
    config.num_items = next_id - 1

    return u_train, u_val, u_test, item_counts, pop_map


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        scale = math.log(10000) / max(half_dim - 1, 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -scale)
        embeddings = time[:, None].float() * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        if embeddings.size(-1) < self.dim:
            embeddings = F.pad(embeddings, (0, self.dim - embeddings.size(-1)))
        return embeddings


class TransformerEncoder(nn.Module):
    def __init__(self, num_items: int, config: CDDSRConfig):
        super().__init__()
        self.item_emb = nn.Embedding(num_items + 1, config.hidden_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(config.max_len, config.hidden_dim)
        self.emb_dropout = nn.Dropout(config.dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=config.hidden_dim * 4,
            dropout=config.dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=config.num_layers)
        self.ln_output = nn.LayerNorm(config.hidden_dim)

    def forward(self, item_seq):
        seq_len = item_seq.size(1)
        x = self.item_emb(item_seq)
        pos = torch.arange(seq_len, device=item_seq.device).unsqueeze(0)
        x = self.emb_dropout(x + self.pos_emb(pos))
        mask = torch.triu(torch.ones(seq_len, seq_len, device=item_seq.device), diagonal=1).bool()
        output = self.transformer(x, mask=mask, is_causal=True)
        return self.ln_output(output[:, -1, :])


class DiffusionHead(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.3):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.net = nn.Sequential(
            nn.Linear(dim * 3, dim * 4),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim * 8),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 8, dim * 4),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x, t, cond):
        t_emb = self.time_mlp(t)
        return self.net(torch.cat([x, cond, t_emb], dim=-1))


class CDDSRModel(nn.Module):
    def __init__(self, num_items: int, config: CDDSRConfig):
        super().__init__()
        self.config = config
        self.encoder = TransformerEncoder(num_items, config)
        self.diffusion = DiffusionHead(config.hidden_dim, config.dropout)
        self.w_int = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim, bias=False),
            nn.LayerNorm(config.hidden_dim),
        )
        self.w_bias = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim, bias=False),
            nn.LayerNorm(config.hidden_dim),
        )
        self.pop_predictor = nn.Sequential(
            nn.Linear(config.hidden_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def encode_parts(self, item_seq):
        h_raw = self.encoder(item_seq)
        h_int = self.w_int(h_raw)
        h_bias = self.w_bias(h_raw)
        return h_raw, h_int, h_bias

    def make_condition(self, h_int, h_bias, alpha=1.0):
        # L2-normalize each head, then re-normalize the mixture.
        h_int = F.normalize(h_int, p=2, dim=-1)
        h_bias = F.normalize(h_bias, p=2, dim=-1)
        condition = alpha * h_int + (1 - alpha) * h_bias
        condition = F.normalize(condition, p=2, dim=-1)
        return condition

    def maybe_drop_condition(self, condition, h_int):
        if not self.training:
            return condition
        batch_size = condition.size(0)
        rand_mask = torch.rand(batch_size, device=condition.device)
        mask_uncond = rand_mask < self.config.p_uncond
        condition = torch.where(mask_uncond.unsqueeze(-1), torch.zeros_like(condition), condition)
        mask_bias_drop = (rand_mask >= self.config.p_uncond) & (
            rand_mask < self.config.p_uncond + self.config.p_bias_drop
        )
        return torch.where(mask_bias_drop.unsqueeze(-1), h_int, condition)
    
    def get_ipw_weights(self, target_pop):
        propensity = target_pop.squeeze(-1) + 0.05
        sample_weights = 1.0 / propensity
        sample_weights = sample_weights / sample_weights.mean().clamp_min(1e-6)
        return torch.clamp(sample_weights, min=0.1, max=5.0)

    def forward(self, item_seq, target_item, t, betas, alphas_cumprod, target_pop):
        if item_seq.size(0) == 0:
            zero = torch.tensor(0.0, device=item_seq.device)
            return zero, zero, zero, zero

        h_raw, h_int, h_bias = self.encode_parts(item_seq)

        h_int_norm = F.normalize(h_int, p=2, dim=-1)
        h_bias_norm = F.normalize(h_bias, p=2, dim=-1)

        # Orthogonality on the normalized heads is exactly squared cosine.
        loss_orth = torch.mean(torch.sum(h_int_norm * h_bias_norm, dim=-1).pow(2))
        loss_pop = F.mse_loss(self.pop_predictor(h_bias), target_pop)

        condition = self.maybe_drop_condition(
            self.make_condition(h_int_norm, h_bias_norm, alpha=0.5), h_int_norm
        )
        
        x_0 = self.encoder.item_emb(target_item).squeeze(1).detach()
        x_0 = F.normalize(x_0, p=2, dim=-1)
        noise = torch.randn_like(x_0)
        alpha_bar = alphas_cumprod[t][:, None]
        x_t = torch.sqrt(alpha_bar) * x_0 + torch.sqrt(1 - alpha_bar) * noise

        pred_x0 = self.diffusion(x_t, t, condition)
        loss_diff_raw = F.mse_loss(pred_x0, x_0, reduction="none").mean(dim=-1)
        loss_diff = (loss_diff_raw * self.get_ipw_weights(target_pop)).mean()

        logits = torch.matmul(h_raw, self.encoder.item_emb.weight.T)
        loss_ce = F.cross_entropy(logits, target_item.squeeze(1))
        return loss_ce, loss_diff, loss_orth, loss_pop

    @torch.no_grad()
    def generate(self, item_seq, betas, alphas_cumprod, guidance_scale=None, alpha=1.0):
        if item_seq.size(0) == 0:
            return torch.empty(0, self.config.hidden_dim, device=item_seq.device)

        guidance_scale = self.config.guidance_scale if guidance_scale is None else guidance_scale
        batch_size = item_seq.size(0)
        hidden_dim = self.config.hidden_dim
        device = item_seq.device

        _, h_int, h_bias = self.encode_parts(item_seq)
        cond_cf = self.make_condition(h_int, h_bias, alpha=alpha)
        cond_uncond = torch.zeros_like(cond_cf)

        x = torch.randn(batch_size, hidden_dim, device=device)
        alphas = 1.0 - betas
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        for i in reversed(range(self.config.timesteps)):
            t = torch.full((batch_size,), i, device=device, dtype=torch.long)
            x_in = torch.cat([x, x])
            t_in = torch.cat([t, t])
            c_in = torch.cat([cond_cf, cond_uncond])
            pred_cond, pred_uncond = self.diffusion(x_in, t_in, c_in).chunk(2)
            pred_x0 = pred_uncond + guidance_scale * (pred_cond - pred_uncond)

            alpha_bar = alphas_cumprod[i]
            alpha_bar_prev = alphas_cumprod_prev[i]
            beta = betas[i]
            coef1 = torch.sqrt(alpha_bar_prev) * beta / (1 - alpha_bar)
            coef2 = torch.sqrt(1 - beta) * (1 - alpha_bar_prev) / (1 - alpha_bar)
            mu = coef1 * pred_x0 + coef2 * x

            if i > 0:
                noise = torch.randn_like(x)
                sigma = torch.sqrt(beta * (1 - alpha_bar_prev) / (1 - alpha_bar))
                x = mu + sigma * noise
            else:
                x = mu
        return x


def get_cosine_schedule(timesteps: int, s: float = 0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5).pow(2)
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, 0.0001, 0.9999)


def target_pop_tensor(target, pop_map: Dict[int, float], device):
    return torch.FloatTensor([pop_map.get(item.item(), 0.0) for item in target.squeeze(1)]).to(device).unsqueeze(1)


def build_stage_optimizer(model: nn.Module, config: CDDSRConfig, stage: int):
    if stage in (1, 2):
        return optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )

    encoder_ids = set(map(id, model.encoder.parameters()))
    base_params = [p for p in model.parameters() if id(p) not in encoder_ids and p.requires_grad]
    return optim.Adam(
        [
            {"params": filter(lambda p: p.requires_grad, model.encoder.parameters()), "lr": 1e-5},
            {"params": base_params, "lr": 1e-4},
        ],
        weight_decay=config.weight_decay,
    )


def set_stage_trainable(model: nn.Module, stage: int) -> None:
    if stage == 1:
        for param in model.parameters():
            param.requires_grad = True
    elif stage == 2:
        for param in model.parameters():
            param.requires_grad = False
        modules = [model.diffusion, model.w_int, model.w_bias, model.pop_predictor]
        for module in modules:
            for param in module.parameters():
                param.requires_grad = True
    else:
        for param in model.parameters():
            param.requires_grad = True


def build_pop_groups(item_counts, num_items, head_ratio=0.2, tail_ratio=0.5):
    """
    Partition items into Head / Mid / Tail by popularity (interaction count).
    - Head: top `head_ratio` items by popularity (default 20%).
    - Tail: bottom `tail_ratio` items by popularity (default 50%).
    - Mid:  everything in between.
    Returns three sets of item ids.
    """
    sorted_items = sorted(
        [(i, item_counts.get(i, 0)) for i in range(1, num_items + 1)],
        key=lambda x: -x[1],
    )
    n = len(sorted_items)
    head_cut = int(n * head_ratio)
    tail_cut = int(n * (1 - tail_ratio))

    head_set = set(i for i, _ in sorted_items[:head_cut])
    tail_set = set(i for i, _ in sorted_items[tail_cut:])
    mid_set = set(i for i, _ in sorted_items[head_cut:tail_cut])
    return head_set, mid_set, tail_set

@torch.no_grad()
def evaluate_metrics(model, dataloader, betas, alphas_cumprod, item_counts, config, alpha=0.0):
    model.eval()
    all_item_embs = F.normalize(model.encoder.item_emb.weight[1:], p=2, dim=-1)

    # Build head/mid/tail item groups for stratified metrics.
    head_set, mid_set, tail_set = build_pop_groups(
        item_counts, config.num_items, head_ratio=0.2, tail_ratio=0.5
    )

    metrics = {k: {
        "hits": [], "ndcgs": [], "pops": [], "unique_items": set(),
        # Per-group buckets.
        "head_hits": [], "head_ndcgs": [],
        "mid_hits":  [], "mid_ndcgs":  [],
        "tail_hits": [], "tail_ndcgs": [],
    } for k in config.top_k_list}

    for seq, target in dataloader:
        if seq.size(0) == 0:
            continue
        seq = seq.to(config.device)
        target = target.squeeze().to(config.device)
        gen_emb = F.normalize(
            model.generate(seq, betas, alphas_cumprod, config.guidance_scale, alpha=alpha),
            p=2, dim=-1,
        )
        scores = torch.matmul(gen_emb, all_item_embs.T)
        _, topk_indices = torch.topk(scores, max(config.top_k_list), dim=-1)
        topk_indices = topk_indices + 1
        topk_cpu = topk_indices.cpu().numpy()
        target_cpu = target.cpu().numpy()

        for b in range(seq.size(0)):
            gt = int(target_cpu[b])
            preds = topk_cpu[b]

            # Which popularity group does the ground-truth item belong to?
            if gt in head_set:
                gt_group = "head"
            elif gt in tail_set:
                gt_group = "tail"
            else:
                gt_group = "mid"

            for k in config.top_k_list:
                k_preds = preds[:k]
                hit = gt in k_preds
                ndcg = 1.0 / np.log2(np.where(k_preds == gt)[0][0] + 2) if hit else 0.0

                metrics[k]["hits"].append(1 if hit else 0)
                metrics[k]["ndcgs"].append(ndcg)
                metrics[k]["pops"].append(sum(item_counts.get(i, 0) for i in k_preds) / k)
                metrics[k]["unique_items"].update(k_preds.tolist())

                # Per-group bookkeeping.
                if gt_group == "head":
                    metrics[k]["head_hits"].append(1 if hit else 0)
                    metrics[k]["head_ndcgs"].append(ndcg)
                elif gt_group == "mid":
                    metrics[k]["mid_hits"].append(1 if hit else 0)
                    metrics[k]["mid_ndcgs"].append(ndcg)
                else:
                    metrics[k]["tail_hits"].append(1 if hit else 0)
                    metrics[k]["tail_ndcgs"].append(ndcg)

    def _safe_mean(lst):
        return float(np.mean(lst)) if lst else 0.0

    results = {}
    for k in config.top_k_list:
        if not metrics[k]["hits"]:
            continue
        results[k] = {
            "hr": float(np.mean(metrics[k]["hits"])),
            "ndcg": float(np.mean(metrics[k]["ndcgs"])),
            "arp": float(np.mean(metrics[k]["pops"])),
            "cov": float(len(metrics[k]["unique_items"]) / max(config.num_items, 1)),
            # Stratified head / mid / tail metrics.
            "hr_head":   _safe_mean(metrics[k]["head_hits"]),
            "hr_mid":    _safe_mean(metrics[k]["mid_hits"]),
            "hr_tail":   _safe_mean(metrics[k]["tail_hits"]),
            "ndcg_head": _safe_mean(metrics[k]["head_ndcgs"]),
            "ndcg_mid":  _safe_mean(metrics[k]["mid_ndcgs"]),
            "ndcg_tail": _safe_mean(metrics[k]["tail_ndcgs"]),
            # Per-group sample counts (identical across K values).
            "n_head": len(metrics[k]["head_hits"]),
            "n_mid":  len(metrics[k]["mid_hits"]),
            "n_tail": len(metrics[k]["tail_hits"]),
        }
    return results

