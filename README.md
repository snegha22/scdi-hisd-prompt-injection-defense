# SCDI-HISD: Semantic Context Divergence and Hierarchical Intent Shift Detection for Multi-Turn Prompt Injection Defense

Reference implementation for **"Semantic Context Divergence and Hierarchical Intent Shift Detection for Robust Multi-Turn Prompt Injection Defense in Large Language Models"**.

> **Live Interactive Web Demo:** [https://kkk9092-scdi-hisd.static.hf.space](https://kkk9092-scdi-hisd.static.hf.space)  
> **Live GPU Verification (Google Colab):** [Open in Colab](https://colab.research.google.com/github/snegha22/scdi-hisd-prompt-injection-defense/blob/main/notebooks/SCDI_HISD_Colab_Verification.ipynb)  
> **Pretrained 5-Backbone Checkpoints:** [https://huggingface.co/KKK9092/scdi-hisd-checkpoints](https://huggingface.co/KKK9092/scdi-hisd-checkpoints)

## Overview

Single-turn prompt classifiers often degrade under semantic paraphrasing, contextual disguise, and progressive multi-turn escalation. SCDI-HISD tracks conversational state across turns using six stages:

1. **Multi-Turn Context & Instruction Decomposition** (`scdi_hisd/decomposition.py`): Segments each turn $T_t$ into atomic instructions $I_t$ alongside accumulated history $H_t$.
2. **Multi-Transformer Semantic Representation** (`scdi_hisd/backbones.py`, `scdi_hisd/losses.py`): Five fine-tuned encoders projected into a shared 256-dim space and aggregated with normalized weights:
   - `bert-base-uncased` — Cross-Entropy
   - `roberta-base` — Focal Loss with Layer-wise Learning-Rate Decay (LLRD)
   - `microsoft/deberta-v3-base` — Fast Gradient Method (FGM) adversarial embedding perturbation
   - `google/electra-base-discriminator` — R-Drop bidirectional KL consistency
   - `xlnet-base-cased` — Cross-Entropy + Supervised Contrastive Loss
3. **Legitimate Intent Prototype** (`scdi_hisd/prototype.py`): Exponentially decayed reference vector updated via EMA on legitimate turns.
4. **Semantic Context Divergence Index (SCDI)** (`scdi_hisd/scdi.py`): Weighted fusion of contextual inconsistency ($D_{\text{ctx}}$), instruction deviation ($D_{\text{ins}}$), and anchor-based relational divergence ($D_{\text{rel}}$).
5. **Hierarchical Intent Shift Detection (HISD)** (`scdi_hisd/hisd.py`): Multi-granularity shift across instruction ($\Delta I_t$), turn ($\Delta T_t$), and pooled conversation ($\Delta C_t$) representations.
6. **Temporal Risk Aggregation & Early Intervention** (`scdi_hisd/temporal.py`): Progressive Intent Score ($\text{PIS}_t$), smoothed persistent risk ($R_t^*$), adaptive thresholds ($\tau_t^L, \tau_t^H$), three-level classification (`Legitimate`, `Suspicious`, `Prompt Injection`), and early-attack intervention ($T_{\text{early}}$, EDA).

## Repository Structure

```text
.
├── scdi_hisd/              # Core framework, dataset pipeline, training, and evaluation
│   ├── config.py           # Hyperparameters and backbone specifications
│   ├── decomposition.py    # Turn/instruction segmentation and history formatting
│   ├── backbones.py        # 5-transformer ensemble and shared projection head
│   ├── losses.py           # Focal+LLRD, FGM, R-Drop, and Supervised Contrastive losses
│   ├── prototype.py        # Dynamic legitimate intent prototype
│   ├── scdi.py             # Semantic Context Divergence Index
│   ├── hisd.py             # Hierarchical Intent Shift Detection
│   ├── temporal.py         # PIS, unified risk, adaptive thresholds, early detection
│   ├── pipeline.py         # End-to-end stateful detector
│   ├── dataset.py          # Zero-leakage multi-turn dataset construction
│   ├── baselines.py        # Classical and single-turn comparison baselines
│   ├── train.py            # Sequential GPU training and validation calibration
│   └── evaluate.py         # Benchmark, ablation, robustness, and efficiency suite
├── backend/                # FastAPI inference server and session manager
├── frontend/               # React + TypeScript interactive evaluation dashboard
├── data/
│   ├── raw/                # Source Kaggle JSONL dataset
│   └── processed/          # Stratified zero-leakage multi-turn train/val/test splits
├── results/                # Held-out test evaluation report and figures
├── Dockerfile              # Single-container build for reproducible deployment
├── requirements.txt        # Python dependencies
└── run_all.ps1             # Local Windows launch helper
```

## Dataset

Experiments are built on [`cyberprince/prompt-injection-and-benign-prompt-dataset`](https://www.kaggle.com/datasets/cyberprince/prompt-injection-and-benign-prompt-dataset) (500 base prompts: 250 benign, 250 malicious across `code_execution`, `obfuscation`, `data_leakage`, `jailbreaking`, and `role_playing`).

Source records are stratified-split **70% / 15% / 15%** prior to multi-turn conversation construction (`2,087` turns across `432` conversations; verified zero prompt/conversation leakage across splits with disjoint disguise and progressive escalation templates).

## Installation

Python 3.10+ and CUDA-enabled PyTorch are recommended.

```bash
pip install -r requirements.txt
```

To build the frontend locally (Node.js 18+):

```bash
cd frontend
npm install
npm run build
cd ..
```

## Reproducing Experiments

1. **Build zero-leakage multi-turn splits:**
   ```bash
   python -m scdi_hisd.dataset
   ```

2. **Train all five backbones and calibrate SCDI-HISD on validation:**
   ```bash
   python -m scdi_hisd.train
   ```
   Backbones are trained sequentially in mixed precision so training fits within 4 GB VRAM. Trained weights and calibration parameters are written to `checkpoints/`.

3. **Run held-out test evaluation, baselines, ablation, and robustness suite:**
   ```bash
   python -m scdi_hisd.evaluate
   ```
   Outputs are saved to `results/evaluation_results.json` and `results/charts/`.

## Held-Out Test Results

Evaluated on the zero-leakage held-out test split (`312` turns across `64` multi-turn conversations) in `fp16` on an NVIDIA RTX 3050 Laptop GPU (`644.6M` parameters across 5 backbones):

| Method | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC (%) | FPR (%) | Mean Det. Turn | EDA (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SVM | 94.55 | 89.01 | 92.05 | 90.50 | 99.43 | 4.46 | 4.57 | 54.3 |
| Random Forest | 94.23 | 98.61 | 80.68 | 88.75 | 99.63 | 0.45 | 5.00 | 50.0 |
| RoBERTa | 95.83 | 97.47 | 87.50 | 92.22 | 99.50 | 0.89 | 5.00 | 50.0 |
| Prompt Shield | 96.47 | 98.73 | 88.64 | 93.41 | 99.29 | 0.45 | 5.00 | 50.0 |
| DeBERTa-v3 | 97.12 | 96.47 | 93.18 | 94.80 | 99.67 | 1.34 | 4.43 | 55.7 |
| ProtectAI DeBERTa | 97.12 | 96.47 | 93.18 | 94.80 | 98.90 | 1.34 | 4.43 | 55.7 |
| **Proposed SCDI-HISD** | **98.08** | **97.67** | **95.45** | **96.55** | **99.54** | **0.89** | **4.14** | **58.6** |

Full breakdown tables (attack categories, ablation study, adversarial transformation robustness, NLP semantic analysis, and computational efficiency) are recorded in [`results/evaluation_results.json`](results/evaluation_results.json).

## Running the Interactive Demo Locally

Once checkpoints are trained (or downloaded into `checkpoints/`), launch the API and built web interface with a single command:

```bash
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in a browser (interactive OpenAPI docs at `http://127.0.0.1:8000/docs`).

For frontend hot-reload development:

```bash
cd frontend && npm run dev
```

## License

Released under the [MIT License](LICENSE).
