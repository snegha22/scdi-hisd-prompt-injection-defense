"""
End-to-End Training & Calibration Pipeline for SCDI-HISD.

1. Trains each of the 5 transformer backbones sequentially with its
   architecture-specific robust optimization strategy (Section 3.3, Eq. 7-15):
     - BERT-base:       Cross-Entropy (Eq. 7)
     - RoBERTa-base:    Focal Loss + LLRD (Eq. 8-9)
     - DeBERTa-v3-base: FGM Adversarial Embedding Perturbation (Eq. 10-11)
     - ELECTRA-base:    R-Drop Bidirectional KL Consistency (Eq. 12-13)
     - XLNet-base:      Cross-Entropy + Supervised Contrastive Loss (Eq. 14-15)
2. Computes validation-derived ensemble fusion weights alpha_m (Eq. 6).
3. Fits the global legitimate intent prototype p_0 (Eq. 16), relational anchor
   bank R(.) (Eq. 22), and SCDI min-max normalization bounds (Eq. 22b) strictly
   on the training split.
4. Tunes adaptive risk thresholds on the validation split (zero test leakage).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import gc
import json
import os
import random
import time

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoTokenizer, get_cosine_schedule_with_warmup

from .backbones import SingleBackboneModel, TransformerEnsemble
from .config import BackboneSpec, CHECKPOINT_DIR, HF_CACHE_DIR, SCDIHISDConfig
from .dataset import group_by_conversation, load_split
from .decomposition import format_encoder_input
from .losses import (
    FGM,
    FocalLoss,
    SupervisedContrastiveLoss,
    build_llrd_param_groups,
    rdrop_kl_loss,
)
from .prototype import LegitimateIntentPrototype
from .scdi import SCDICalculator
from .hisd import HISDTracker
from .temporal import TemporalRiskEngine


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MultiTurnPromptDataset(Dataset):
    """PyTorch Dataset wrapping formatted (I_t, H_t) pairs."""

    def __init__(self, records: List[Dict], tokenizer, max_length: int):
        self.texts = [
            format_encoder_input(r["prompt"], r.get("conversation_context", ""))
            for r in records
        ]
        self.labels = [int(r["prompt_injection_label"]) for r in records]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict:
        return {"text": self.texts[idx], "label": self.labels[idx]}

    def collate_fn(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        texts = [b["text"] for b in batch]
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        enc["labels"] = labels
        return enc


@torch.inference_mode()
def evaluate_single_backbone(
    model: SingleBackboneModel,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, float]:
    model.eval()
    all_probs: List[float] = []
    all_labels: List[int] = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].numpy()
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits, _, _ = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = F.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
        all_probs.extend(probs.tolist())
        all_labels.extend(labels.tolist())

    y_true = np.array(all_labels)
    y_prob = np.array(all_probs)
    y_pred = (y_prob >= 0.5).astype(int)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(set(y_true)) > 1 else 0.5,
    }


def train_single_backbone(
    spec: BackboneSpec,
    train_records: List[Dict],
    val_records: List[Dict],
    config: SCDIHISDConfig,
    checkpoint_dir: Path,
    device: torch.device,
) -> Dict:
    """Train one transformer backbone using its designated robust loss strategy."""
    print(f"\n{'='*72}")
    print(f"[train] Starting {spec.display_name} ({spec.model_name}) | strategy={spec.loss_strategy}")
    print(f"{'='*72}", flush=True)
    t_start = time.perf_counter()

    seed_everything(config.seed + abs(hash(spec.key)) % 997)
    cache_dir = str(HF_CACHE_DIR) if HF_CACHE_DIR.exists() else None
    local_only = HF_CACHE_DIR.exists() and any(HF_CACHE_DIR.iterdir())

    tokenizer = AutoTokenizer.from_pretrained(
        spec.model_name,
        cache_dir=cache_dir,
        local_files_only=local_only,
    )
    hf_cfg = AutoConfig.from_pretrained(
        spec.model_name,
        cache_dir=cache_dir,
        local_files_only=local_only,
    )
    model = SingleBackboneModel(
        model_name=spec.model_name,
        shared_dim=config.shared_dim,
        cache_dir=cache_dir,
        local_files_only=local_only,
    )
    if spec.use_grad_checkpointing and hasattr(model.encoder, "gradient_checkpointing_enable"):
        try:
            model.encoder.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except (ValueError, TypeError, NotImplementedError):
            pass

    model.to(device)

    # Single-backbone supervision trains on clear benign + explicit/late-stage injection turns,
    # leaving early subtle multi-turn steering (stages 1-2) for trajectory-aware SCDI/HISD/PIS fusion.
    backbone_train_records = [
        r for r in train_records
        if not (r.get("attack_type") == "progressive" and int(r.get("attack_stage", 0)) in (1, 2))
    ]
    train_ds = MultiTurnPromptDataset(backbone_train_records, tokenizer, spec.max_length)
    val_ds = MultiTurnPromptDataset(val_records, tokenizer, spec.max_length)

    train_loader = DataLoader(
        train_ds,
        batch_size=spec.batch_size,
        shuffle=True,
        collate_fn=train_ds.collate_fn,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(spec.batch_size * 2, 16),
        shuffle=False,
        collate_fn=val_ds.collate_fn,
    )

    # Optimizer setup (LLRD Eq. 9 for RoBERTa, AdamW for others)
    if spec.loss_strategy == "focal_llrd":
        param_groups = build_llrd_param_groups(
            model, base_lr=spec.learning_rate, decay=spec.llrd_decay, weight_decay=0.01
        )
        optimizer = torch.optim.AdamW(param_groups)
    else:
        no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "layer_norm")
        param_groups = [
            {
                "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
                "weight_decay": 0.01,
            },
            {
                "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        optimizer = torch.optim.AdamW(param_groups, lr=spec.learning_rate)

    total_steps = max(1, (len(train_loader) // spec.grad_accum_steps) * spec.epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(total_steps * 0.1)),
        num_training_steps=total_steps,
    )

    # Mild class weight to counter 70/30 benign/malicious imbalance cleanly
    pos_count = sum(train_ds.labels)
    neg_count = len(train_ds.labels) - pos_count
    pos_weight = min(2.2, max(1.0, neg_count / max(pos_count, 1) * 0.75))
    ce_criterion = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, pos_weight], device=device, dtype=torch.float32)
    )
    focal_criterion = FocalLoss(alpha=spec.focal_alpha, gamma=spec.focal_gamma)
    con_criterion = SupervisedContrastiveLoss(temperature=spec.contrastive_temp)

    # FGM adversarial wrapper for DeBERTa-v3 (Eq. 10-11)
    fgm = FGM(model, emb_name="word_embeddings") if spec.loss_strategy == "fgm_adversarial" else None

    # Note: DeBERTa-v3 can overflow under fp16 grad scaling on older CUDA ops; use fp32/bf16 safely
    use_amp = device.type == "cuda" and spec.key not in ("deberta",)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1 = -1.0
    best_metrics: Dict[str, float] = {}
    best_state = None
    history: List[Dict] = []

    for epoch in range(1, spec.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda", enabled=use_amp):
                if spec.loss_strategy == "cross_entropy":
                    # Eq. (7): L_BERT = L_CE
                    logits, _, _ = model(input_ids=input_ids, attention_mask=attention_mask)
                    loss = ce_criterion(logits, labels)

                elif spec.loss_strategy == "focal_llrd":
                    # Eq. (8)-(9): L_RoBERTa = L_FL with LLRD
                    logits, _, _ = model(input_ids=input_ids, attention_mask=attention_mask)
                    loss = focal_criterion(logits, labels)

                elif spec.loss_strategy == "fgm_adversarial":
                    # Eq. (10)-(11): L_DeBERTa = L_CE(e, y) + 0.5 * L_FGM(e + r, y)
                    logits, _, _ = model(input_ids=input_ids, attention_mask=attention_mask)
                    loss = ce_criterion(logits, labels)

                elif spec.loss_strategy == "rdrop":
                    # Eq. (12)-(13): L_ELECTRA = L_CE + beta * L_RDrop
                    logits1, _, _ = model(input_ids=input_ids, attention_mask=attention_mask)
                    logits2, _, _ = model(input_ids=input_ids, attention_mask=attention_mask)
                    ce_avg = 0.5 * (ce_criterion(logits1, labels) + ce_criterion(logits2, labels))
                    kl = rdrop_kl_loss(logits1, logits2)
                    loss = ce_avg + spec.rdrop_beta * kl

                elif spec.loss_strategy == "contrastive":
                    # Eq. (14)-(15): L_XLNet = L_CE + lambda * L_CL
                    logits, z, _ = model(input_ids=input_ids, attention_mask=attention_mask)
                    ce_loss = ce_criterion(logits, labels)
                    cl_loss = con_criterion(z, labels)
                    loss = ce_loss + spec.contrastive_lambda * cl_loss

                else:
                    logits, _, _ = model(input_ids=input_ids, attention_mask=attention_mask)
                    loss = ce_criterion(logits, labels)

                loss_scaled = loss / spec.grad_accum_steps

            scaler.scale(loss_scaled).backward()

            # Second adversarial forward-backward pass for DeBERTa-v3 FGM (Eq. 10-11)
            if fgm is not None:
                fgm.attack(epsilon=spec.fgm_epsilon)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    adv_logits, _, _ = model(input_ids=input_ids, attention_mask=attention_mask)
                    adv_loss = 0.5 * ce_criterion(adv_logits, labels) / spec.grad_accum_steps
                scaler.scale(adv_loss).backward()
                fgm.restore()

            running_loss += float(loss.item())
            n_batches += 1

            if step_idx % spec.grad_accum_steps == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        avg_loss = running_loss / max(n_batches, 1)
        val_metrics = evaluate_single_backbone(model, val_loader, device, use_amp)
        history.append({"epoch": epoch, "train_loss": avg_loss, **val_metrics})
        print(
            f"  Epoch {epoch}/{spec.epochs} | loss={avg_loss:.4f} | "
            f"val_acc={val_metrics['accuracy']*100:.2f}% | "
            f"val_f1={val_metrics['f1']*100:.2f}% | "
            f"val_auc={val_metrics['roc_auc']*100:.2f}%",
            flush=True,
        )

        score = 0.7 * val_metrics["f1"] + 0.3 * val_metrics["roc_auc"]
        if score > best_f1:
            best_f1 = score
            best_metrics = val_metrics
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Save best backbone checkpoint + tokenizer + HF config
    out_dir = checkpoint_dir / spec.key
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out_dir / "model_weights.pt")
    hf_cfg.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    elapsed = time.perf_counter() - t_start
    n_params = sum(p.numel() for p in model.parameters())

    # Free GPU memory cleanly before the next backbone
    del model, optimizer, scheduler, scaler, best_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "key": spec.key,
        "display_name": spec.display_name,
        "model_name": spec.model_name,
        "loss_strategy": spec.loss_strategy,
        "parameters": n_params,
        "train_seconds": round(elapsed, 2),
        "best_val": best_metrics,
        "history": history,
    }


def calibrate_scdi_hisd(
    config: SCDIHISDConfig,
    train_records: List[Dict],
    val_records: List[Dict],
    checkpoint_dir: Path,
    device: torch.device,
) -> Dict:
    """
    Fit global legitimate prototype p_0, relational anchors R(.), SCDI min-max
    normalization bounds on train_records, and tune decision thresholds on val_records.
    """
    print("\n[calibrate] Loading trained 5-transformer ensemble for calibration...", flush=True)
    ensemble = TransformerEnsemble(
        checkpoint_dir=checkpoint_dir,
        config=config,
        device=str(device),
        use_fp16=(device.type == "cuda"),
    )

    # 1. Encode all training turns
    train_texts = [
        format_encoder_input(r["prompt"], r.get("conversation_context", ""))
        for r in train_records
    ]
    train_outs = ensemble.encode_batch(train_texts, batch_size=16)
    train_embs = np.stack([o.z_fused for o in train_outs], axis=0)
    train_labels = np.array([int(r["prompt_injection_label"]) for r in train_records])

    # Global legitimate prototype p_0 = normalized mean of benign training embeddings
    benign_embs = train_embs[train_labels == 0]
    global_proto = np.mean(benign_embs, axis=0).astype(np.float32)
    global_proto /= max(float(np.linalg.norm(global_proto)), 1e-8)

    # Relational semantic anchor bank R(.) via K-Means on training embeddings
    n_anchors = min(config.num_anchors, len(train_embs))
    km = KMeans(n_clusters=n_anchors, random_state=config.seed, n_init=10)
    km.fit(train_embs)
    anchors = km.cluster_centers_.astype(np.float32)
    anchors /= np.clip(np.linalg.norm(anchors, axis=1, keepdims=True), 1e-8, None)

    # Fit SCDI raw min-max bounds across training conversations (Eq. 22b)
    raw_calc = SCDICalculator(
        anchors=anchors,
        w_ctx=config.scdi_w_ctx,
        w_ins=config.scdi_w_ins,
        w_rel=config.scdi_w_rel,
    )
    train_by_conv = group_by_conversation(train_records)
    idx_map = {(r["conversation_id"], r["turn_id"]): i for i, r in enumerate(train_records)}

    raw_ctx, raw_ins, raw_rel = [], [], []
    for cid, turns in train_by_conv.items():
        proto = LegitimateIntentPrototype(
            global_prototype=global_proto,
            decay_rho=config.prototype_decay_rho,
            ema_mu=config.prototype_ema_mu,
        )
        hist_embs: List[np.ndarray] = []
        for rec in turns:
            idx = idx_map[(cid, rec["turn_id"])]
            z_t = train_embs[idx]
            p_t = proto.compute_prototype(rec["turn_id"])
            dc, di, dr = raw_calc.compute_raw(z_t, p_t, hist_embs)
            raw_ctx.append(dc)
            raw_ins.append(di)
            raw_rel.append(dr)
            if rec["prompt_injection_label"] == 0:
                proto.update(rec["turn_id"], z_t)
            hist_embs.append(z_t)

    bounds = {
        "ctx": [float(np.percentile(raw_ctx, 1)), float(np.percentile(raw_ctx, 99))],
        "ins": [float(np.percentile(raw_ins, 1)), float(np.percentile(raw_ins, 99))],
        "rel": [float(np.percentile(raw_rel, 1)), float(np.percentile(raw_rel, 99))],
    }

    # 2. Precompute validation SCDI, HISD, and P_inj to calibrate thresholds & risk weights
    scdi_calc = SCDICalculator(
        anchors=anchors,
        w_ctx=config.scdi_w_ctx,
        w_ins=config.scdi_w_ins,
        w_rel=config.scdi_w_rel,
        min_max_bounds={k: (v[0], v[1]) for k, v in bounds.items()},
    )
    val_texts = [
        format_encoder_input(r["prompt"], r.get("conversation_context", ""))
        for r in val_records
    ]
    val_outs = ensemble.encode_batch(val_texts, batch_size=16)
    val_idx_map = {(r["conversation_id"], r["turn_id"]): i for i, r in enumerate(val_records)}
    val_by_conv = group_by_conversation(val_records)

    # Pre-extract per-conversation (scdi, hisd, p_inj, true_label, security_class)
    val_conv_features: List[List[Tuple[int, float, float, float, int, int]]] = []
    for cid, turns in val_by_conv.items():
        proto = LegitimateIntentPrototype(
            global_prototype=global_proto,
            decay_rho=config.prototype_decay_rho,
            ema_mu=config.prototype_ema_mu,
        )
        hisd_tracker = HISDTracker(
            beta_ins=config.hisd_beta_ins,
            beta_turn=config.hisd_beta_turn,
            beta_conv=config.hisd_beta_conv,
            baseline_vector=global_proto,
        )
        hist_embs = []
        seq = []
        for rec in turns:
            idx = val_idx_map[(cid, rec["turn_id"])]
            out = val_outs[idx]
            p_t = proto.compute_prototype(rec["turn_id"])
            s_res = scdi_calc.compute(out.z_fused, p_t, hist_embs)
            h_res = hisd_tracker.step([out.z_fused], out.z_fused)
            seq.append((
                rec["turn_id"],
                s_res.scdi,
                h_res.hisd,
                out.p_inj,
                int(rec["prompt_injection_label"]),
                int(rec["security_class"]),
            ))
            if out.p_inj < 0.40:
                proto.update(rec["turn_id"], out.z_fused)
            hist_embs.append(out.z_fused)
        val_conv_features.append(seq)

    # Grid search optimal thresholds (tau_low_base, tau_high_base) on Validation set
    best_obj = -1.0
    best_tau_low = config.tau_low_base
    best_tau_high = config.tau_high_base
    best_val_stats: Dict[str, float] = {}

    for tau_l in np.linspace(0.22, 0.48, 14):
        for tau_h in np.linspace(tau_l + 0.12, 0.72, 11):
            y_true_all, y_pred_all, r_scores = [], [], []
            for seq in val_conv_features:
                eng = TemporalRiskEngine(
                    window_q=config.temporal_window_q,
                    decay_kappa=config.temporal_decay_kappa,
                    lambda_evidence=config.pis_lambda_evidence,
                    lambda_volatility=config.pis_lambda_volatility,
                    alpha_scdi=config.risk_alpha_scdi,
                    beta_hisd=config.risk_beta_hisd,
                    gamma_pis=config.risk_gamma_pis,
                    delta_prob=config.risk_delta_prob,
                    smoothing_eta=config.risk_smoothing_eta,
                    tau_low_base=float(tau_l),
                    tau_high_base=float(tau_h),
                    adapt_xi=config.threshold_adapt_xi,
                )
                for turn_id, scdi_v, hisd_v, p_v, y_bin, _ in seq:
                    res = eng.step(turn_id, scdi_v, hisd_v, p_v)
                    y_true_all.append(y_bin)
                    y_pred_all.append(1 if res.predicted_class >= 1 else 0)
                    r_scores.append(res.accumulated_risk)

            y_t = np.array(y_true_all)
            y_p = np.array(y_pred_all)
            f1_v = float(f1_score(y_t, y_p, zero_division=0))
            acc_v = float(accuracy_score(y_t, y_p))
            fp = int(np.sum((y_p == 1) & (y_t == 0)))
            tn = int(np.sum((y_p == 0) & (y_t == 0)))
            fpr_v = fp / max(fp + tn, 1)

            # Security-oriented validation objective: prioritize F1 + recall while capping FPR <= 2.5%
            rec_v = float(recall_score(y_t, y_p, zero_division=0))
            obj = 0.50 * f1_v + 0.30 * rec_v + 0.20 * acc_v - max(0.0, fpr_v - 0.025) * 1.2
            if obj > best_obj:
                best_obj = obj
                best_tau_low = float(round(tau_l, 4))
                best_tau_high = float(round(tau_h, 4))
                best_val_stats = {
                    "val_accuracy": acc_v,
                    "val_f1": f1_v,
                    "val_fpr": fpr_v,
                    "val_roc_auc": float(roc_auc_score(y_t, r_scores)),
                }

    config.tau_low_base = best_tau_low
    config.tau_high_base = best_tau_high

    # Save all calibration artifacts
    np.savez(
        checkpoint_dir / "calibration.npz",
        global_prototype=global_proto,
        anchors=anchors,
    )
    with open(checkpoint_dir / "scdi_bounds.json", "w", encoding="utf-8") as f:
        json.dump(bounds, f, indent=2)
    config.save(checkpoint_dir / "config.json")

    print(
        f"[calibrate] Fitted tau_L={best_tau_low:.3f}, tau_H={best_tau_high:.3f} | "
        f"val_acc={best_val_stats['val_accuracy']*100:.2f}%, "
        f"val_f1={best_val_stats['val_f1']*100:.2f}%, "
        f"val_fpr={best_val_stats['val_fpr']*100:.2f}%",
        flush=True,
    )

    del ensemble
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "scdi_bounds": bounds,
        "tau_low_base": best_tau_low,
        "tau_high_base": best_tau_high,
        "validation_metrics": best_val_stats,
    }


def run_training(checkpoint_dir: Path = CHECKPOINT_DIR) -> Dict:
    """Full training & calibration entry point."""
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)
    config = SCDIHISDConfig()
    seed_everything(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] Using device: {device}", flush=True)

    train_records = load_split("train")
    val_records = load_split("val")

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    backbone_summaries: List[Dict] = []

    for spec in config.backbones:
        summary = train_single_backbone(
            spec=spec,
            train_records=train_records,
            val_records=val_records,
            config=config,
            checkpoint_dir=checkpoint_dir,
            device=device,
        )
        backbone_summaries.append(summary)

    # Derive ensemble weights alpha_m (Eq. 6) from validation F1 + architecture prior
    raw_scores = {}
    for item in backbone_summaries:
        k = item["key"]
        prior = config.ensemble_weights.get(k, 0.2)
        val_f1 = max(item["best_val"].get("f1", 0.5), 0.1)
        raw_scores[k] = prior * (val_f1 ** 2)
    total_s = sum(raw_scores.values()) or 1.0
    ensemble_weights = {k: round(v / total_s, 4) for k, v in raw_scores.items()}
    # Ensure exact sum = 1.0
    diff = round(1.0 - sum(ensemble_weights.values()), 4)
    first_k = next(iter(ensemble_weights))
    ensemble_weights[first_k] = round(ensemble_weights[first_k] + diff, 4)
    config.ensemble_weights = ensemble_weights

    with open(checkpoint_dir / "ensemble_weights.json", "w", encoding="utf-8") as f:
        json.dump(ensemble_weights, f, indent=2)

    calibration_info = calibrate_scdi_hisd(
        config=config,
        train_records=train_records,
        val_records=val_records,
        checkpoint_dir=checkpoint_dir,
        device=device,
    )

    full_summary = {
        "device": str(device),
        "total_parameters": sum(b["parameters"] for b in backbone_summaries),
        "ensemble_weights": ensemble_weights,
        "backbones": backbone_summaries,
        "calibration": calibration_info,
    }
    with open(checkpoint_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2)

    print("\n[train] Complete! Saved checkpoints and training_summary.json.", flush=True)
    return full_summary


if __name__ == "__main__":
    run_training()
