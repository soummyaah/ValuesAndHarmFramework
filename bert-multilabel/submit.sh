#!/bin/bash
# One array task = one run. Normally launched by launch.py, which sets the array
# range, job name, time and memory per model:
#   sbatch --array=0-17 --job-name=multilabel_deberta_v3_idea_only ... \
#       bert-multilabel/submit.sh --grid multilabel --only model=deberta_v3 --only variant=idea_only
# All arguments are passed to train.py; this script adds --sweep-index.
#SBATCH --output=logs/slurm/%x_%A_%a.out
#SBATCH --error=logs/slurm/%x_%A_%a.err
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --requeue
# B: signal the batch shell, which exec's into python, so train.py gets SIGTERM
# 120 s before the time limit, checkpoints, and requeues itself.
#SBATCH --signal=B:TERM@120

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

if [ -f .env ]; then
    set -a
    # shellcheck disable=SC1091
    source .env
    set +a
fi

module purge >/dev/null 2>&1 || true
module load cuda/12.4.1 >/dev/null 2>&1

export HF_HOME=/network/scratch/s/sharmas/.cache/huggingface
export HF_HUB_CACHE="${HF_HOME}"
# All three checkpoints are already cached; avoid 100+ concurrent Hub lookups.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false
# W&B local run files (also the offline fallback) persist under logs/wandb.
export WANDB_DIR="${WANDB_DIR:-${PWD}/logs/wandb}"
mkdir -p "${WANDB_DIR}"

# .venv/bin/python points into the shared ~/.local/share/uv; fail early if a node cannot resolve it.
if [ ! -x .venv/bin/python ]; then
    echo "ERROR: .venv/bin/python not runnable on ${SLURMD_NODENAME:-$(hostname)}" >&2
    exit 3
fi
source .venv/bin/activate
echo "job ${SLURM_JOB_ID:-none} array ${SLURM_ARRAY_JOB_ID:-none}_${SLURM_ARRAY_TASK_ID:-none} on ${SLURMD_NODENAME:-$(hostname)} $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

exec python bert-multilabel/train.py "$@" --sweep-index "${SLURM_ARRAY_TASK_ID}"
