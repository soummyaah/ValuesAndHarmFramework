"""
Performance Evaluation & Threshold Tuning.

Computes classification metrics (Macro F1, AUROC, Precision, Recall, AUPRC) across multi-label 
dimensions, and tunes optimal decision thresholds on validation outputs.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

# Threshold grid evaluated during validation threshold selection
THRESHOLD_GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)
HEADLINE = "mean_macro_f1"


def dimension_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict[str, float | int | None]:
    """Calculate performance metrics for a single binary classification dimension."""
    y_true = y_true.astype(int)
    pred = (prob >= threshold).astype(int)
    has_both_classes = len(np.unique(y_true)) == 2

    f1_pos = float(f1_score(y_true, pred, pos_label=1, zero_division=0))
    f1_neg = float(f1_score(y_true, pred, pos_label=0, zero_division=0))

    return {
        "threshold": float(threshold),
        "macro_f1": (f1_pos + f1_neg) / 2.0,
        "f1_pos": f1_pos,
        "f1_neg": f1_neg,
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "accuracy": float((pred == y_true).mean()),
        "auroc": float(roc_auc_score(y_true, prob)) if has_both_classes else None,
        "auprc_pos": float(average_precision_score(y_true, prob)) if has_both_classes else None,
        "auprc_neg": float(average_precision_score(1 - y_true, 1 - prob)) if has_both_classes else None,
        "pred_pos_rate": float(pred.mean()),
        "true_pos_rate": float(y_true.mean()),
        "support_pos": int(y_true.sum()),
        "support_neg": int((1 - y_true).sum()),
    }


def tune_threshold(y_true: np.ndarray, prob: np.ndarray) -> float:
    """Search THRESHOLD_GRID to identify decision threshold maximizing Macro-F1 score."""
    y_true = y_true.astype(int)
    best_t, best_score = 0.5, (-1.0, 0.0)

    for t in THRESHOLD_GRID:
        pred = (prob >= t).astype(int)
        macro_f1 = (f1_score(y_true, pred, pos_label=1, zero_division=0) + f1_score(y_true, pred, pos_label=0, zero_division=0)) / 2.0
        # Tie-breaker logic: pick threshold closest to 0.5 if scores are identical
        score_key = (macro_f1, -abs(t - 0.5))
        if score_key > best_score:
            best_t, best_score = float(t), score_key

    return best_t


def tune_thresholds(y_true: np.ndarray, prob: np.ndarray) -> list[float]:
    """Find macro-F1 maximizing threshold for every column/dimension."""
    return [tune_threshold(y_true[:, d], prob[:, d]) for d in range(y_true.shape[1])]


def evaluate(y_true: np.ndarray, prob: np.ndarray, thresholds: list[float], labels: tuple[str, ...]) -> dict:
    """Compute per-dimension and aggregated metrics across all outputs."""
    per_dim = {name: dimension_metrics(y_true[:, d], prob[:, d], thresholds[d]) for d, name in enumerate(labels)}
    pred = (prob >= np.asarray(thresholds)[None, :]).astype(int)
    
    aurocs = [m["auroc"] for m in per_dim.values() if m["auroc"] is not None]
    auprcs = [m["auprc_pos"] for m in per_dim.values() if m["auprc_pos"] is not None]

    return {
        HEADLINE: float(np.mean([m["macro_f1"] for m in per_dim.values()])),
        "micro_f1": float(f1_score(y_true.astype(int), pred, average="micro", zero_division=0)),
        "mean_f1_pos": float(np.mean([m["f1_pos"] for m in per_dim.values()])),
        "mean_auroc": float(np.mean(aurocs)) if aurocs else None,
        "mean_auprc_pos": float(np.mean(auprcs)) if auprcs else None,
        "n": int(y_true.shape[0]),
        "per_dim": per_dim,
    }


def edge_thresholds(thresholds: list[float], labels: tuple[str, ...]) -> list[str]:
    """Identify dimensions where tuned thresholds landed at extreme boundaries (0.01 or 0.99)."""
    lo, hi = THRESHOLD_GRID[0], THRESHOLD_GRID[-1]
    return [name for name, t in zip(labels, thresholds) if t <= lo or t >= hi]


def _fmt(val: float | None) -> str:
    return "  -  " if val is None else f"{val:.3f}"


def format_report(report: dict, title: str) -> str:
    """Format evaluation outputs into a clean terminal report string."""
    cols = [
        ("macroF1", "macro_f1"), ("F1+", "f1_pos"), ("F1-", "f1_neg"),
        ("prec", "precision"), ("rec", "recall"), ("AUROC", "auroc"),
        ("AUPRC+", "auprc_pos"), ("AUPRC-", "auprc_neg"),
        ("pred+", "pred_pos_rate"), ("true+", "true_pos_rate"), ("thr", "threshold"),
    ]
    width = max(len(name) for name in report["per_dim"]) + 2
    header = title + "\n" + "dimension".ljust(width) + " ".join(h.rjust(7) for h, _ in cols) + "   n+/n"
    
    rows = [header]
    for name, m in report["per_dim"].items():
        vals = " ".join(_fmt(m[key]).rjust(7) for _, key in cols)
        rows.append(f"{name.ljust(width)}{vals}   {m['support_pos']}/{report['n']}")
        
    summary = (
        f"mean macro-F1 {report[HEADLINE]:.4f} | micro-F1 {report['micro_f1']:.4f} | "
        f"mean F1+ {report['mean_f1_pos']:.4f} | mean AUROC {_fmt(report['mean_auroc'])} | "
        f"mean AUPRC+ {_fmt(report['mean_auprc_pos'])}"
    )
    rows.append(summary)
    return "\n".join(rows)


def flatten_for_logging(report: dict, prefix: str) -> dict[str, float]:
    """Flatten nested evaluation metric dictionary for logging to tracking frameworks (e.g. W&B)."""
    flat = {f"{prefix}/{k}": v for k, v in report.items() if k != "per_dim" and v is not None}
    for name, m in report["per_dim"].items():
        for k, v in m.items():
            if v is not None:
                flat[f"{prefix}/{name}/{k}"] = v
    return flat