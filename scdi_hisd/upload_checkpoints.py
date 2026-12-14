"""
Export trained SCDI-HISD checkpoints in fp16 (~1.24 GB total) and upload them
to a Hugging Face Model repository for reproducible cloud demo hosting.

Usage:
    python -m scdi_hisd.upload_checkpoints --repo-id <hf-username>/scdi-hisd-checkpoints
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import tempfile

from huggingface_hub import HfApi
import torch

from .config import CHECKPOINT_DIR


KEEP_ROOT_FILES = [
    "calibration.npz",
    "config.json",
    "ensemble_weights.json",
    "scdi_bounds.json",
    "training_summary.json",
]
BACKBONE_DIRS = ["bert", "roberta", "deberta", "electra", "xlnet"]


def export_fp16_bundle(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)

    for fname in KEEP_ROOT_FILES:
        src = src_dir / fname
        if src.exists():
            shutil.copy2(src, dst_dir / fname)

    for key in BACKBONE_DIRS:
        b_src = src_dir / key
        if not b_src.exists():
            continue
        b_dst = dst_dir / key
        b_dst.mkdir(parents=True, exist_ok=True)
        for item in b_src.iterdir():
            if not item.is_file():
                continue
            if item.name == "model_weights.pt":
                state = torch.load(item, map_location="cpu", weights_only=True)
                half_state = {
                    k: (v.half() if torch.is_floating_point(v) else v)
                    for k, v in state.items()
                }
                torch.save(half_state, b_dst / "model_weights.pt")
            else:
                shutil.copy2(item, b_dst / item.name)
        print(f"[export] Packed {key} (fp16)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload fp16 SCDI-HISD checkpoints to Hugging Face Hub.")
    parser.add_argument("--repo-id", required=True, help="Target HF repo, e.g. snegha22/scdi-hisd-checkpoints")
    parser.add_argument("--token", default=None, help="Optional HF write token (or use `huggingface-cli login`)")
    args = parser.parse_args()

    api = HfApi(token=args.token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="scdi_hisd_fp16_") as tmp:
        export_dir = Path(tmp)
        export_fp16_bundle(CHECKPOINT_DIR, export_dir)
        print(f"[upload] Uploading bundle to https://huggingface.co/{args.repo_id} ...", flush=True)
        api.upload_folder(
            folder_path=str(export_dir),
            repo_id=args.repo_id,
            repo_type="model",
            commit_message="Upload calibrated fp16 SCDI-HISD 5-transformer ensemble checkpoints",
        )
    print(f"[done] Checkpoints published at https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
