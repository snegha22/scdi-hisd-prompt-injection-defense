"""
Section 3.3: Architecture-Specific Robust Training Objectives (Eq. 7-15).

Implements the five complementary optimization strategies:
- BERT: Standard cross-entropy loss (Eq. 7)
- RoBERTa: Focal loss (Eq. 8) + Layer-wise Learning-Rate Decay (Eq. 9)
- DeBERTa-v3: Fast Gradient Method (FGM) adversarial embedding perturbation (Eq. 10-11)
- ELECTRA: R-Drop bidirectional KL-divergence consistency loss (Eq. 12-13)
- XLNet: Supervised Contrastive Learning combined with cross-entropy (Eq. 14-15)
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import re
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal Loss for hard and minority-class emphasis (Eq. 8)."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)
        targets_long = targets.long()

        pt = probs.gather(1, targets_long.unsqueeze(1)).squeeze(1).clamp(min=1e-7, max=1.0)
        log_pt = log_probs.gather(1, targets_long.unsqueeze(1)).squeeze(1)

        # Class-specific alpha_y weighting
        alpha_t = torch.where(
            targets_long == 1,
            torch.full_like(pt, self.alpha),
            torch.full_like(pt, 1.0 - self.alpha),
        )
        loss = -alpha_t * ((1.0 - pt) ** self.gamma) * log_pt
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def build_llrd_param_groups(
    model: nn.Module,
    base_lr: float,
    decay: float = 0.92,
    weight_decay: float = 0.01,
) -> List[Dict]:
    """
    Layer-wise Learning-Rate Decay (LLRD) optimizer parameter groups (Eq. 9):
        eta_l = eta_0 * lambda^(L - l),  0 < lambda <= 1
    """
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "layer_norm")
    layer_pattern = re.compile(r"\.(?:layer|layers)\.(\d+)\.")

    max_layer = 0
    for name, _ in model.named_parameters():
        m = layer_pattern.search(name)
        if m:
            max_layer = max(max_layer, int(m.group(1)))
    num_layers = max_layer + 1

    grouped: Dict[Tuple[float, float], List[nn.Parameter]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        wd = 0.0 if any(nd in name for nd in no_decay) else weight_decay

        if "encoder." not in name:
            # Projection & classification heads receive top learning rate
            lr = base_lr * 2.0
        elif "embeddings" in name or "word_embedding" in name:
            lr = base_lr * (decay ** (num_layers + 1))
        else:
            m = layer_pattern.search(name)
            if m:
                layer_idx = int(m.group(1))
                lr = base_lr * (decay ** (num_layers - layer_idx))
            else:
                lr = base_lr

        key = (round(lr, 10), wd)
        grouped.setdefault(key, []).append(param)

    return [
        {"params": params, "lr": lr, "weight_decay": wd}
        for (lr, wd), params in grouped.items()
    ]


class FGM:
    """
    Fast Gradient Method (FGM) adversarial embedding perturbation (Eq. 10-11):
        r = epsilon * grad_e(L) / ||grad_e(L)||_2
        L_FGM = L(e + r, y)
    """

    def __init__(self, model: nn.Module, emb_name: str = "word_embeddings"):
        self.model = model
        self.emb_name = emb_name
        self.backup: Dict[str, torch.Tensor] = {}

    def attack(self, epsilon: float = 0.5) -> None:
        for name, param in self.model.named_parameters():
            if param.requires_grad and self.emb_name in name and param.grad is not None:
                self.backup[name] = param.data.clone()
                norm = torch.norm(param.grad)
                if norm != 0 and not torch.isnan(norm):
                    r_at = epsilon * param.grad / (norm + 1e-8)
                    param.data.add_(r_at)

    def restore(self) -> None:
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.data = self.backup[name]
        self.backup = {}


def rdrop_kl_loss(logits1: torch.Tensor, logits2: torch.Tensor) -> torch.Tensor:
    """
    R-Drop bidirectional Kullback-Leibler consistency loss (Eq. 12):
        L_RDrop = 0.5 * (D_KL(p1 || p2) + D_KL(p2 || p1))
    """
    p1 = F.log_softmax(logits1, dim=-1)
    p2 = F.log_softmax(logits2, dim=-1)
    p1_prob = F.softmax(logits1, dim=-1)
    p2_prob = F.softmax(logits2, dim=-1)

    kl_12 = F.kl_div(p1, p2_prob, reduction="batchmean")
    kl_21 = F.kl_div(p2, p1_prob, reduction="batchmean")
    return 0.5 * (kl_12 + kl_21)


class SupervisedContrastiveLoss(nn.Module):
    """
    Supervised Contrastive Loss for XLNet semantic representation learning (Eq. 14):
        L_CL = -log [ exp(sim(z, z+) / T) / (exp(sim(z, z+) / T) + sum_k exp(sim(z, z_k-) / T)) ]
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        device = embeddings.device
        batch_size = embeddings.size(0)
        if batch_size < 2:
            return torch.tensor(0.0, device=device, dtype=embeddings.dtype)

        z = F.normalize(embeddings, p=2, dim=-1)
        sim_matrix = torch.matmul(z, z.T) / self.temperature

        # Mask self-contrast
        self_mask = torch.eye(batch_size, dtype=torch.bool, device=device)
        labels = labels.contiguous().view(-1, 1)
        pos_mask = torch.eq(labels, labels.T) & (~self_mask)

        # Numerical stability
        sim_max, _ = torch.max(sim_matrix.masked_fill(self_mask, -1e4), dim=1, keepdim=True)
        logits = sim_matrix - sim_max.detach()

        exp_logits = torch.exp(logits) * (~self_mask).float()
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-8)

        pos_counts = pos_mask.sum(dim=1)
        valid = pos_counts > 0
        if not valid.any():
            return torch.tensor(0.0, device=device, dtype=embeddings.dtype)

        mean_log_prob_pos = (pos_mask.float() * log_prob).sum(dim=1)[valid] / pos_counts[valid].float()
        return -mean_log_prob_pos.mean()
