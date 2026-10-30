#!/bin/bash
# End-to-end smoke test on one GPU (~10 min). Writes only to results/bert-multilabel/smoke*/
# and W&B project ethics-multilabel-smoke.
#   sbatch --partition=main --gres=gpu:1 --cpus-per-task=4 --mem=24G --time=00:45:00 bert-multilabel/smoke_test.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
module load cuda/12.4.1 >/dev/null 2>&1 || true
export HF_HOME=/network/scratch/s/sharmas/.cache/huggingface HF_HUB_CACHE=/network/scratch/s/sharmas/.cache/huggingface HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false WANDB_DIR="${PWD}/logs/wandb"
mkdir -p "$WANDB_DIR"
source .venv/bin/activate
nvidia-smi --query-gpu=name --format=csv,noheader
T="python bert-multilabel/train.py --experiment smoke --wandb-project ethics-multilabel-smoke"
TINY="--max-train-samples 64 --max-eval-samples 40 --epochs 2"
RUN=results/bert-multilabel/smoke/multilabel/all/brief_plus_idea/distilbert/lr2e-05_bs16_ep2_wu0.06_wd0.01_ml256_pw-none_fp32/seed_1

echo "=== 1. interrupt at step 3: last.pt must exist; then resume (distilbert, W&B online)"
$T $TINY --model distilbert --variant brief_plus_idea --interrupt-at-step 3
test -f "$RUN/last.pt" && echo "OK last.pt present after interrupt ($(du -sh "$RUN/last.pt" | cut -f1))"
$T $TINY --model distilbert --variant brief_plus_idea
echo "=== 2. after completion: done.json + best/ persist, last.pt deleted"
test -f "$RUN/done.json" && test -f "$RUN/best/model.safetensors" && test -f "$RUN/best/meta.json"
test ! -e "$RUN/last.pt" && test ! -e "$RUN/best.tmp"
ls -la "$RUN" "$RUN/best"
echo "OK persistent best/ only: $(du -sh "$RUN/best" | cut -f1)"
echo "=== 3. rerun is skipped via done.json"
$T $TINY --model distilbert --variant brief_plus_idea | grep "Done already"

echo "=== 4. full-size DeBERTa run (multilabel, brief_plus_idea, no W&B): checkpoint size"
/usr/bin/time -f "TIMING deberta_v3 %e s" $T --model deberta_v3 --variant brief_plus_idea --no-wandb --experiment smoke_full
FULL=$(ls -d results/bert-multilabel/smoke_full/multilabel/all/brief_plus_idea/deberta_v3/*/seed_1)
test ! -e "$FULL/last.pt"
du -sh "$FULL/best" "$FULL"

echo "=== 5. aggregate + inference from the saved checkpoint"
python bert-multilabel/aggregate.py --experiment smoke_full
python - <<'EOF'
import pandas as pd
d = pd.read_csv("data/classifier/ethics_test_set.csv").head(50)
d.loc[3, "Split_Ideas"] = ""
d.to_csv("results/bert-multilabel/smoke/infer_input.csv", index=False)
EOF
python bert-multilabel/infer.py --checkpoint "$FULL/best" --input results/bert-multilabel/smoke/infer_input.csv \
    --context-column inference.brief_text --output results/bert-multilabel/smoke/infer_out.csv
head -3 results/bert-multilabel/smoke/infer_out.csv
echo "SMOKE TEST PASSED"
