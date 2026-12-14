"""
Pre-download the five HuggingFace transformer backbones into checkpoints/hf_cache
so training, evaluation, and inference execute fully offline.
"""

from __future__ import annotations

import os
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .config import HF_CACHE_DIR, SCDIHISDConfig


def download_all() -> None:
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)
    cfg = SCDIHISDConfig()
    for spec in cfg.backbones:
        print(f"[download] Fetching {spec.display_name} ({spec.model_name})...", flush=True)
        AutoConfig.from_pretrained(spec.model_name, cache_dir=str(HF_CACHE_DIR))
        AutoTokenizer.from_pretrained(spec.model_name, cache_dir=str(HF_CACHE_DIR))
        AutoModel.from_pretrained(spec.model_name, cache_dir=str(HF_CACHE_DIR))
        print(f"[download] Cached {spec.key} successfully.", flush=True)


if __name__ == "__main__":
    download_all()
