"""
Section 3.2: Robust Transformer-Based Semantic Representation (Eq. 4-6).

Encodes each instruction I_t and its historical context H_t across five
complementary transformer architectures (BERT, RoBERTa, DeBERTa-v3, ELECTRA, XLNet),
projects each representation into a shared semantic space R^d (Eq. 5), and fuses
them via weighted ensemble aggregation (Eq. 6).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .config import BackboneSpec, HF_CACHE_DIR, SCDIHISDConfig


class SingleBackboneModel(nn.Module):
    """
    Single transformer backbone with shared semantic projection and classifier head.

    Implements:
      h_t^(m) = f_{theta_m}(I_t, H_t)         (Eq. 4)
      z_t^(m) = W_m h_t^(m) + b_m             (Eq. 5)
      logits^(m) = Classifier(z_t^(m))
    """

    def __init__(
        self,
        model_name: str,
        shared_dim: int = 256,
        dropout: float = 0.15,
        cache_dir: Optional[str] = None,
        local_files_only: bool = False,
        from_config_only: bool = False,
    ):
        super().__init__()
        self.model_name = model_name
        self.shared_dim = shared_dim

        cfg = AutoConfig.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        if from_config_only:
            self.encoder = AutoModel.from_config(cfg)
        else:
            self.encoder = AutoModel.from_pretrained(
                model_name,
                config=cfg,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
            )

        hidden_size = cfg.hidden_size
        self.dropout = nn.Dropout(dropout)
        # Eq. (5): linear projection into common semantic space + LayerNorm
        self.projection = nn.Linear(hidden_size, shared_dim)
        self.proj_norm = nn.LayerNorm(shared_dim)
        self.classifier = nn.Linear(shared_dim, 2)

    def _pool(self, last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Attention-masked mean pooling across sequence tokens."""
        mask = attention_mask.unsqueeze(-1).type_as(last_hidden)
        summed = (last_hidden * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-6)
        return summed / denom

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None and "token_type_ids" in self.encoder.forward.__code__.co_varnames:
            kwargs["token_type_ids"] = token_type_ids

        outputs = self.encoder(**kwargs)
        hidden = self._pool(outputs.last_hidden_state, attention_mask)  # h_t^(m)
        z = self.proj_norm(self.projection(self.dropout(hidden)))       # z_t^(m)
        logits = self.classifier(self.dropout(F.gelu(z)))
        return logits, z, hidden


@dataclass
class EnsembleOutput:
    """Fused multi-transformer semantic vector and injection probability."""

    z_fused: np.ndarray                         # shape (shared_dim,)
    p_inj: float                                # fused injection probability [0, 1]
    per_model_probs: Dict[str, float]           # individual backbone P_inj^(m)
    per_model_embeddings: Dict[str, np.ndarray] # individual z_t^(m)
    inference_ms: float


class TransformerEnsemble:
    """
    Multi-transformer ensemble executing Eq. (4)-(6) for real-time and batch inference.

    Runs all 5 fine-tuned backbones in fp16 on CUDA (when available) so the entire
    ~780M-parameter ensemble fits comfortably inside 4 GB VRAM with low latency.
    """

    def __init__(
        self,
        checkpoint_dir: Path,
        config: SCDIHISDConfig,
        device: Optional[str] = None,
        use_fp16: bool = True,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.config = config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.use_fp16 = use_fp16 and self.device.type == "cuda"

        self.models: Dict[str, SingleBackboneModel] = {}
        self.tokenizers: Dict[str, AutoTokenizer] = {}
        self.max_lengths: Dict[str, int] = {}
        self.weights: Dict[str, float] = {}
        self.total_parameters: int = 0

        self._load_all()

    def _load_all(self) -> None:
        weights_file = self.checkpoint_dir / "ensemble_weights.json"
        if weights_file.exists():
            with open(weights_file, "r", encoding="utf-8") as f:
                saved_weights = json.load(f)
        else:
            saved_weights = dict(self.config.ensemble_weights)

        loaded_keys: List[str] = []
        cache_dir = str(HF_CACHE_DIR) if HF_CACHE_DIR.exists() else None

        for spec in self.config.backbones:
            backbone_dir = self.checkpoint_dir / spec.key
            weights_path = backbone_dir / "model_weights.pt"
            if not weights_path.exists():
                continue

            tokenizer = AutoTokenizer.from_pretrained(
                str(backbone_dir),
                local_files_only=True,
            )
            model = SingleBackboneModel(
                model_name=str(backbone_dir),
                shared_dim=self.config.shared_dim,
                cache_dir=cache_dir,
                local_files_only=True,
                from_config_only=True,
            )
            state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state_dict, strict=True)
            model.eval()
            if self.use_fp16:
                model.half()
            else:
                model.float()
            model.to(self.device)

            self.models[spec.key] = model
            self.tokenizers[spec.key] = tokenizer
            self.max_lengths[spec.key] = spec.max_length
            self.total_parameters += sum(p.numel() for p in model.parameters())
            loaded_keys.append(spec.key)

        if not loaded_keys:
            raise FileNotFoundError(
                f"No trained backbone checkpoints found under {self.checkpoint_dir}. "
                "Run `python -m scdi_hisd.train` first."
            )

        # Normalize alpha_m so sum_m alpha_m = 1 (Eq. 6)
        raw_w = {k: float(saved_weights.get(k, 1.0 / len(loaded_keys))) for k in loaded_keys}
        total_w = sum(raw_w.values()) or 1.0
        self.weights = {k: v / total_w for k, v in raw_w.items()}

    @torch.inference_mode()
    def encode_batch(self, formatted_texts: List[str], batch_size: int = 16) -> List[EnsembleOutput]:
        """Encode a batch of formatted (I_t, H_t) strings through all 5 backbones."""
        n = len(formatted_texts)
        if n == 0:
            return []

        per_model_z: Dict[str, np.ndarray] = {}
        per_model_p: Dict[str, np.ndarray] = {}

        t0 = time.perf_counter()
        for key, model in self.models.items():
            tokenizer = self.tokenizers[key]
            max_len = self.max_lengths[key]
            z_chunks = []
            p_chunks = []

            for start in range(0, n, batch_size):
                chunk = formatted_texts[start : start + batch_size]
                enc = tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                    return_tensors="pt",
                )
                input_ids = enc["input_ids"].to(self.device)
                attention_mask = enc["attention_mask"].to(self.device)

                with torch.amp.autocast("cuda", enabled=self.use_fp16):
                    logits, z, _ = model(input_ids=input_ids, attention_mask=attention_mask)
                    probs = F.softmax(logits.float(), dim=-1)[:, 1]

                z_norm = F.normalize(z.float(), p=2, dim=-1)
                z_chunks.append(z_norm.cpu().numpy())
                p_chunks.append(probs.cpu().numpy())

            per_model_z[key] = np.concatenate(z_chunks, axis=0)
            per_model_p[key] = np.concatenate(p_chunks, axis=0)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_sample_ms = elapsed_ms / max(n, 1)

        results: List[EnsembleOutput] = []
        for idx in range(n):
            z_fused = np.zeros(self.config.shared_dim, dtype=np.float32)
            p_fused = 0.0
            m_probs: Dict[str, float] = {}
            m_embs: Dict[str, np.ndarray] = {}

            for key, alpha in self.weights.items():
                z_m = per_model_z[key][idx]
                p_m = float(per_model_p[key][idx])
                z_fused += alpha * z_m
                p_fused += alpha * p_m
                m_probs[key] = p_m
                m_embs[key] = z_m

            norm = float(np.linalg.norm(z_fused))
            if norm > 1e-8:
                z_fused = z_fused / norm

            results.append(
                EnsembleOutput(
                    z_fused=z_fused,
                    p_inj=float(np.clip(p_fused, 0.0, 1.0)),
                    per_model_probs=m_probs,
                    per_model_embeddings=m_embs,
                    inference_ms=per_sample_ms,
                )
            )
        return results

    def encode_single(self, formatted_text: str) -> EnsembleOutput:
        return self.encode_batch([formatted_text], batch_size=1)[0]
