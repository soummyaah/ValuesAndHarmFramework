# BERT Multi-Label Ethics Classifier

Fine-tuned transformer encoder models (DistilBERT, ModernBERT-base, DeBERTa-v3-base) evaluated across 5 ethics dimensions of an idea:

* `Individual harm`
* `Group harm`
* `Self-enhancement`
* `Self-transcendence`
* `Relevance`

## Overview

This repository provides an end-to-end pipeline for training, sweeping, aggregating, and evaluating multi-label and binary encoders.

### Supported Experimental Scopes

* **Multi-label Classification (Default)**: One model with 5 sigmoid output heads ($BCEWithLogitsLoss$).
  * Default sweep: 3 model architectures $\times$ 3 learning rates $\{1\times 10^{-5}, 2\times 10^{-5}, 5\times 10^{-5}\}$ $\times$ 2 batch sizes $\{16, 32\}$ $\times$ 3 random seeds = **54 total runs** (3 SLURM array jobs of 18 tasks).

* **Per-Dimension Binary Classification**: A dedicated binary classifier (1 sigmoid output) for each individual dimension on the same grid (540 total runs).

* **Input Format (`brief_plus_idea`)**: Evaluates context brief text joined with the idea text (`<brief>\n\n<idea>`).

## Setup & Environment

1. **Activate virtual environment**:
   ```bash
   source .venv/bin/activate
   ```

2. **HuggingFace Cache Configuration**:
   Set `HF_HOME` to your preferred storage directory for cached weights and tokenizers:
   ```bash
   export HF_HOME=/path/to/your/cache/huggingface
   export HF_HUB_CACHE=$HF_HOME
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Quickstart & Commands

All commands should be executed from the repository root directory.

### 1. Training a Single Model Run

```bash
# Train a single multi-label model on GPU
python train.py --model deberta_v3 --learning-rate 2e-5 --batch-size 16 --seed 1

# Train a per-dimension binary model for a specific target label
python train.py --labels "Group harm" --model distilbert --learning-rate 2e-5 --batch-size 16 --seed 1
```

### 2. SLURM Hyperparameter Sweeps

```bash
# Dry-run: inspect generated sbatch commands and task manifests without submitting
python launch.py --dry-run

# Submit default multilabel sweep (54 runs across 3 SLURM arrays)
python launch.py

# Submit full experimental grid (multilabel and per-dimension sweeps)
python launch.py --sweeps multilabel per_dim

# Inspect sweep progress and run index mapping
python train.py --list-sweep --grid per_dim
```

### 3. Aggregating Results & Generating Summary Tables

```bash
# Summarize completed runs, compute seed statistics, and export comparison tables
python aggregate.py

# Optionally delete temporary resume files (last.pt) from completed runs to free disk space
python aggregate.py --slim
```

### 4. Running Inference on New Data

```bash
# Score an unlabelled CSV using a saved checkpoint best/ directory
python infer.py --checkpoint results/ethics/multilabel/all/brief_plus_idea/distilbert/lr2e-05_bs16_ep3_wu0.06_wd0.01_ml256_pw-none_fp32/best \
    --input data/classifier/unlabelled_ideas.csv \
    --context-column brief_text \
    --id-column item_id
```

### 5. Running Tests

```bash
# Run unit tests
pytest tests/ -q

# Run GPU smoke test script
sbatch --partition=main --gres=gpu:1 --mem=24G smoke_test.sh
```

## Methodology

* **Loss Function**: `BCEWithLogitsLoss`. Optional positive class weighting (`--pos-weight auto`) is available but off by default; class imbalance is addressed via validation threshold tuning.

* **Model Selection**: Selection metric is the highest validation mean macro-F1 (`mean_macro_f1`). Thresholds are tuned on validation predictions at the best epoch. Hyperparameters are selected based on validation performance averaged over random seeds.

* **Decision Threshold Tuning**: Per-dimension decision thresholds are selected on the validation set from a grid $[0.01, 0.99]$ to maximize macro-F1 (ties broken by proximity to 0.5). Tuned thresholds are stored in `meta.json` and applied automatically during test scoring and inference.

* **Metrics Tracked**:
  * *Per-Dimension*: Macro-F1, Positive Class F1 ($F1^+$), Negative Class F1 ($F1^-$), Precision, Recall, AUROC, Positive/Negative AUPRC, predicted positive rate, support.
  * *Aggregated*: Mean Macro-F1 (Headline metric), Micro-F1, Mean AUROC.

## Output Structure

Results are written to structured subdirectories under `results/<experiment>/`:

```
results/<experiment>/<sweep_type>/<label_slug>/<variant>/<model>/<hp_slug>/seed_<n>/
├── resolved_config.json        # Resolved run parameters
├── metrics.json                # Per-epoch val/test evaluation metrics & tuned thresholds
├── predictions_val.csv         # Validation set output predictions
├── predictions_test.csv        # Test set output predictions
├── done.json                   # Marker indicating run completion
└── best/                       # Optimal checkpoint folder
    ├── model.safetensors       # Model weights
    ├── tokenizer files         # Saved tokenizer configurations
    └── meta.json               # Metadata (labels, tuned thresholds, context config)
```

Aggregated summaries are saved to `results/<experiment>/summary/`:

* `runs.csv`: Flat table containing every completed run.
* `all_configs.{csv,md}`: Mean $\pm$ std performance across seeds per hyperparameter setting.
* `selected_multilabel.{csv,md}`: Best multi-label configuration performance per model.
* `selected_per_dim.{csv,md}`: Best per-dimension configuration performance.
* `comparison.{csv,md}`: Side-by-side comparison of multi-label vs per-dimension classifiers.
* `overall_best.md`: Markdown summary of top-performing models on validation.
* `selected_checkpoints.json`: Paths and execution commands for best representative checkpoints.