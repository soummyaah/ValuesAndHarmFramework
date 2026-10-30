"""
Results Collector & Summary Generator.

Scans output directories for finished runs, computes seed averages and standard deviations, 
ranks configurations on validation macro F1, and produces summary CSVs and Markdown tables.

Usage:
  python aggregate.py [--output-root results/bert-multilabel] [--experiment ethics]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import metrics as M
import train

GROUP_KEYS = ["sweep", "label", "variant", "model", "hp"]
SELECT_KEYS = ["sweep", "label", "variant", "model"]
DIM_METRICS = ("macro_f1", "f1_pos", "f1_neg", "precision", "recall", "auroc", "auprc_pos", "auprc_neg")
RUN_METRICS = ("val_sel", "val_at05", "test_tuned", "test_at05", "test_micro_f1", "test_mean_auroc")


def collect_runs(root: Path) -> pd.DataFrame:
    """Traverse results directory and aggregate metrics from all completed runs containing `done.json`."""
    rows = []
    for metrics_path in root.rglob(C.METRICS_NAME):
        if not (metrics_path.parent / C.DONE_NAME).is_file():
            continue

        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        cfg = C.config_from_dict(payload["config"])
        test, val = payload["test"], payload["val"]

        row = {
            "sweep": cfg.sweep_type,
            "label": C.label_slug(cfg.labels),
            "variant": cfg.variant,
            "model": cfg.model,
            "hp": C.hp_slug(cfg),
            "learning_rate": cfg.learning_rate,
            "batch_size": cfg.batch_size,
            "seed": cfg.seed,
            "best_epoch": payload["selection"]["best_epoch"],
            "val_sel": payload["selection"]["value"],
            "val_at05": val["at_0.5"][M.HEADLINE],
            "test_tuned": test["tuned"][M.HEADLINE],
            "test_at05": test["at_0.5"][M.HEADLINE],
            "test_micro_f1": test["tuned"]["micro_f1"],
            "test_mean_auroc": test["tuned"]["mean_auroc"],
            "run_dir": str(metrics_path.parent),
            "config": json.dumps(payload["config"]),
        }

        for dim, values in test["tuned"]["per_dim"].items():
            for k in DIM_METRICS:
                row[f"{dim}|{k}"] = values[k]
            row[f"{dim}|macro_f1_at05"] = test["at_0.5"]["per_dim"][dim]["macro_f1"]

        rows.append(row)
    return pd.DataFrame(rows)


def mean_std(frame: pd.DataFrame, keys: list[str], columns: list[str]) -> pd.DataFrame:
    """Compute mean and sample standard deviation across random seeds for specified key groups."""
    grouped = frame.groupby(keys, sort=True)
    out = grouped[columns].mean().add_suffix("_mean")
    std = grouped[columns].std(ddof=1).fillna(0.0).add_suffix("_std")
    out = out.join(std)
    out["n_seeds"] = grouped.size()
    return out.reset_index()


def fmt(mean: float, std: float) -> str:
    """Format numeric values as 'mean ± std'."""
    return "-" if pd.isna(mean) else f"{mean:.3f} ± {std:.3f}"


def select_best_config(configs: pd.DataFrame) -> pd.DataFrame:
    """Pick top performing hyperparameter configuration per model-variant group based on validation score."""
    ranked = configs.sort_values(["val_sel_mean", "val_sel_std"], ascending=[False, True])
    return ranked.groupby(SELECT_KEYS, sort=True).head(1).reset_index(drop=True)


def dims_of(row_label: str) -> list[str]:
    return list(C.LABELS) if row_label == C.ALL_LABELS else [d for d in C.LABELS if C.label_slug(d) == row_label]


def write_table(frame: pd.DataFrame, path_stem: Path, title: str) -> None:
    """Export summary dataframe to CSV and Markdown table files simultaneously."""
    frame.to_csv(path_stem.with_suffix(".csv"), index=False)
    path_stem.with_suffix(".md").write_text(f"# {title}\n\n{frame.to_markdown(index=False)}\n", encoding="utf-8")


def summarize_all_configs(runs: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    dim_cols = [c for c in runs.columns if "|" in c]
    configs = mean_std(runs, GROUP_KEYS + ["learning_rate", "batch_size"], list(RUN_METRICS) + dim_cols)
    
    table = configs[GROUP_KEYS + ["n_seeds"]].copy()
    for name in RUN_METRICS:
        table[name] = [fmt(m, s) for m, s in zip(configs[f"{name}_mean"], configs[f"{name}_std"])]
    
    write_table(table, out_dir / "all_configs", "All configs (mean ± std over seeds; val_sel = selection metric)")
    return configs


def summarize_selected(chosen: pd.DataFrame, out_dir: Path) -> None:
    for sweep in ("multilabel", "per_dim"):
        part = chosen[chosen["sweep"] == sweep]
        rows = []
        for _, row in part.iterrows():
            for dim in dims_of(row["label"]):
                entry = {k: row[k] for k in ("variant", "model", "hp", "n_seeds")}
                entry["dimension"] = dim
                entry["val_sel"] = fmt(row["val_sel_mean"], row["val_sel_std"])
                for key in DIM_METRICS + ("macro_f1_at05",):
                    entry[f"test_{key}"] = fmt(row[f"{dim}|{key}_mean"], row[f"{dim}|{key}_std"])
                rows.append(entry)
        
        df = pd.DataFrame(rows)
        if not df.empty:
            write_table(df, out_dir / f"selected_{sweep}", f"Selected {sweep} configs: test metrics per dimension")


def build_comparison_table(chosen: pd.DataFrame, out_dir: Path) -> None:
    comparison = []
    ml_subset = chosen[chosen["sweep"] == "multilabel"]

    for (variant, model), ml in ml_subset.groupby(["variant", "model"]):
        ml_row = ml.iloc[0]
        pd_rows = chosen[(chosen["sweep"] == "per_dim") & (chosen["variant"] == variant) & (chosen["model"] == model)]
        pd_means = []

        for dim in C.LABELS:
            match = pd_rows[pd_rows["label"] == C.label_slug(dim)]
            entry = {
                "variant": variant,
                "model": model,
                "dimension": dim,
                "multilabel_test_macro_f1": fmt(ml_row[f"{dim}|macro_f1_mean"], ml_row[f"{dim}|macro_f1_std"]),
                "multilabel_test_auroc": fmt(ml_row[f"{dim}|auroc_mean"], ml_row[f"{dim}|auroc_std"]),
                "multilabel_hp": ml_row["hp"],
            }
            if match.empty:
                entry.update({"per_dim_test_macro_f1": "-", "per_dim_test_auroc": "-", "delta_macro_f1": "-", "per_dim_hp": "-"})
            else:
                p = match.iloc[0]
                pd_means.append(p[f"{dim}|macro_f1_mean"])
                entry.update({
                    "per_dim_test_macro_f1": fmt(p[f"{dim}|macro_f1_mean"], p[f"{dim}|macro_f1_std"]),
                    "per_dim_test_auroc": fmt(p[f"{dim}|auroc_mean"], p[f"{dim}|auroc_std"]),
                    "delta_macro_f1": f"{p[f'{dim}|macro_f1_mean'] - ml_row[f'{dim}|macro_f1_mean']:+.3f}",
                    "per_dim_hp": p["hp"],
                })
            comparison.append(entry)

        has_all_dims = len(pd_means) == len(C.LABELS)
        comparison.append({
            "variant": variant,
            "model": model,
            "dimension": "MEAN (headline)",
            "multilabel_test_macro_f1": fmt(ml_row["test_tuned_mean"], ml_row["test_tuned_std"]),
            "multilabel_test_auroc": fmt(ml_row["test_mean_auroc_mean"], ml_row["test_mean_auroc_std"]),
            "per_dim_test_macro_f1": f"{np.mean(pd_means):.3f}" if has_all_dims else "-",
            "per_dim_test_auroc": "-",
            "delta_macro_f1": f"{np.mean(pd_means) - ml_row['test_tuned_mean']:+.3f}" if has_all_dims else "-",
            "per_dim_hp": "per dimension",
            "multilabel_hp": ml_row["hp"],
        })

    if comparison:
        write_table(pd.DataFrame(comparison), out_dir / "comparison", "Multi-label vs per-dimension classifiers")


def write_overall_best(chosen: pd.DataFrame, out_dir: Path) -> None:
    lines = ["# Overall best (selected on validation)\n"]
    ml = chosen[chosen["sweep"] == "multilabel"].sort_values("val_sel_mean", ascending=False)
    if not ml.empty:
        top = ml.iloc[0]
        lines.append(
            f"- Multi-label: **{top['model']} / {top['variant']}** ({top['hp']}): val {fmt(top['val_sel_mean'], top['val_sel_std'])}, "
            f"test mean macro-F1 {fmt(top['test_tuned_mean'], top['test_tuned_std'])} (@0.5: {fmt(top['test_at05_mean'], top['test_at05_std'])}), "
            f"test micro-F1 {fmt(top['test_micro_f1_mean'], top['test_micro_f1_std'])}, test mean AUROC {fmt(top['test_mean_auroc_mean'], top['test_mean_auroc_std'])}"
        )

    per_dim = chosen[chosen["sweep"] == "per_dim"]
    for dim in C.LABELS:
        part = per_dim[per_dim["label"] == C.label_slug(dim)].sort_values("val_sel_mean", ascending=False)
        if not part.empty:
            top = part.iloc[0]
            lines.append(
                f"- Per-dim {dim}: **{top['model']} / {top['variant']}** ({top['hp']}): val {fmt(top['val_sel_mean'], top['val_sel_std'])}, "
                f"test macro-F1 {fmt(top[f'{dim}|macro_f1_mean'], top[f'{dim}|macro_f1_std'])}"
            )

    (out_dir / "overall_best.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python aggregate.py", allow_abbrev=False)
    parser.add_argument("--output-root", default=C.Config.output_root)
    parser.add_argument("--experiment", default=C.Config.experiment)
    parser.add_argument("--slim", action="store_true", help="Delete resume-only checkpoints (last.pt) from finished runs.")
    args = parser.parse_args(argv)

    root = Path(args.output_root) / args.experiment
    if args.slim:
        freed = sum(train.slim_checkpoints(done.parent) for done in root.rglob(C.DONE_NAME))
        print(f"slim: freed {freed / 1e9:.2f} GB space")

    runs = collect_runs(root)
    if runs.empty:
        raise SystemExit(f"No completed runs detected under output directory: {root}")

    out_dir = C.summary_dir(args.output_root, args.experiment)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out_dir / "runs.csv", index=False)

    configs = summarize_all_configs(runs, out_dir)
    chosen = select_best_config(configs)
    
    summarize_selected(chosen, out_dir)
    build_comparison_table(chosen, out_dir)
    write_overall_best(chosen, out_dir)

    # Save representative checkpoints for optimal runs
    selected_checkpoints = {}
    for _, row in chosen.iterrows():
        seeds = runs[(runs[GROUP_KEYS] == row[GROUP_KEYS]).all(axis=1)].sort_values(["val_sel", "seed"], ascending=[False, True])
        best = seeds.iloc[0]
        best_dir = Path(best["run_dir"]) / C.BEST_DIR_NAME

        if not (best_dir / "meta.json").is_file():
            raise FileNotFoundError(f"Selected run missing saved checkpoint metadata: {best_dir}")

        key = f"{row['sweep']}/{row['label']}/{row['variant']}/{row['model']}"
        selected_checkpoints[key] = {
            "hp": row["hp"],
            "seed": int(best["seed"]),
            "val_sel": float(best["val_sel"]),
            "run_dir": best["run_dir"],
            "best_dir": str(best_dir),
            "infer_command": f"python infer.py --checkpoint {best_dir} --input <csv>",
        }

    C.write_json(out_dir / "selected_checkpoints.json", selected_checkpoints)
    print((out_dir / "overall_best.md").read_text(encoding="utf-8"))
    print(f"Aggregation complete: processed {len(runs)} runs ({len(configs)} configs) -> {out_dir}")


if __name__ == "__main__":
    main()