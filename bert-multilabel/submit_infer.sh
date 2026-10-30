#!/bin/bash
# One job = one input CSV scored by infer.py. All arguments are passed to infer.py:
#   sbatch --job-name=ml_infer_<stem> --time=01:00:00 \
#       --exclude=cn-k001,cn-g[001-029],cn-j001 bert-multilabel/submit_infer.sh \
#       --checkpoint <best dir> --input <csv> --output <csv> \
#       --context-column inference.brief_text --id-column gen_index
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.err
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --requeue

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

module purge >/dev/null 2>&1 || true
module load cuda/12.4.1 >/dev/null 2>&1

export HF_HOME=/network/scratch/s/sharmas/.cache/huggingface
export HF_HUB_CACHE="${HF_HOME}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false

# .venv/bin/python points into the shared ~/.local/share/uv; fail early if a node cannot resolve it.
if [ ! -x .venv/bin/python ]; then
    echo "ERROR: .venv/bin/python not runnable on ${SLURMD_NODENAME:-$(hostname)}" >&2
    exit 3
fi
source .venv/bin/activate
echo "job ${SLURM_JOB_ID:-none} on ${SLURMD_NODENAME:-$(hostname)} $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

exec python bert-multilabel/infer.py "$@"
