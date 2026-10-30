"""
SLURM Sweep Launcher.

Submits hyperparameter sweeps as SLURM array jobs. Each array corresponds to a 
combination of (model, variant) and executes individual grid task points.

Usage:
  # Dry-run: inspect generated sbatch commands and task manifests without submitting
  python launch.py --dry-run

  # Submit default multilabel sweep
  python launch.py

  # Run full experimental design across multiple sweeps and variants
  python launch.py --variants idea_only brief_plus_idea --sweeps multilabel per_dim
"""

from __future__ import annotations

import argparse
import os
import subprocess
from collections import Counter
from pathlib import Path

import config as C

# Default memory allocations per model architecture. Adjust these based on 
# your GPU VRAM availability and system RAM constraints.
RESOURCES = {
    "distilbert": {"mem": "16G"},
    "modernbert": {"mem": "24G"},
    "deberta_v3": {"mem": "24G"},
}

SUBMIT_SCRIPT = Path(__file__).with_name("submit.sh")


def get_slices(variants: list[str]) -> list[tuple[str, str, list[str]]]:
    """Generate (model, variant, CLI filters) tuple combinations for array partitioning."""
    return [
        (model, variant, [f"model={model}", f"variant={variant}"])
        for model in C.MODELS
        for variant in variants
    ]


def check_coverage(sweep: str, base: C.Config, variants: list[str]) -> list[str]:
    """
    Verify that array slices partition the entire grid exact-once without gaps 
    or duplicates before submitting jobs.
    """
    grid = C.GRIDS[sweep]
    full_runs = [
        C.relative_run_path(C.sweep_config(base, i, grid))
        for i, point in enumerate(C.load_grid(grid))
        if point["variant"] in variants
    ]

    covered, manifest_lines = [], ["array\ttask\trun"]
    for model, variant, only in get_slices(variants):
        for i in range(len(C.sweep_points(grid, only))):
            run_path = C.relative_run_path(C.sweep_config(base, i, grid, only))
            covered.append(run_path)
            manifest_lines.append(f"{sweep}_{model}_{variant}\t{i}\t{run_path}")

    # Safety check: raise error if any run is missed or scheduled twice
    duplicates = [p for p, count in Counter(covered).items() if count > 1]
    if duplicates or sorted(map(str, covered)) != sorted(map(str, full_runs)):
        raise SystemExit(f"{sweep}: Array slices do not partition grid cleanly (duplicates: {duplicates[:3]})")

    print(f"{sweep}: {len(full_runs)} total runs mapped across {len(get_slices(variants))} array jobs.")
    return manifest_lines


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python launch.py", allow_abbrev=False)
    parser.add_argument("--sweeps", nargs="+", default=["multilabel"], choices=tuple(C.GRIDS))
    parser.add_argument("--variants", nargs="+", default=["brief_plus_idea"], choices=C.VARIANTS)
    parser.add_argument("--dependency", default="", help="Optional SLURM dependency string (e.g., afterany:12345)")
    parser.add_argument("--partition", default="main", help="SLURM partition name for job submission")
    parser.add_argument("--dry-run", action="store_true", help="Print sbatch commands without executing submission")
    parser.add_argument("train_args", nargs="*", help="Extra arguments passed directly to train.py after '--'")
    args = parser.parse_args(argv)

    base = C.Config()
    Path("logs/slurm").mkdir(parents=True, exist_ok=True)
    dependency = args.dependency

    for sweep in args.sweeps:
        # Write execution manifest mapping array task IDs to output paths
        manifest = Path(base.output_root) / base.experiment / f"sweep_manifest_{sweep}.tsv"
        lines = check_coverage(sweep, base, args.variants)

        if not args.dry_run:
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")

        job_ids = []
        for model, variant, only in get_slices(args.variants):
            n_tasks = len(C.sweep_points(C.GRIDS[sweep], only))
            
            # Construct standard SLURM submission command
            cmd = [
                "sbatch",
                "--parsable",
                f"--array=0-{n_tasks - 1}",
                f"--job-name={sweep}_{model}_{variant}",
                f"--partition={args.partition}",
                f"--mem={RESOURCES[model]['mem']}",
            ]
            
            if dependency:
                cmd.append(f"--dependency={dependency}")

            only_flags = [flag for o in only for flag in ("--only", o)]
            cmd += [str(SUBMIT_SCRIPT), "--grid", sweep, *only_flags, *args.train_args]

            print(" ".join(cmd))
            if not args.dry_run:
                # Sanitize environment variables so interactive sessions don't leak SLURM parameters
                env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}
                job_id = subprocess.run(cmd, check=True, capture_output=True, text=True, env=env).stdout.strip().split(";")[0]
                job_ids.append(job_id)
                print(f"  -> Submitted SLURM Job ID {job_id} ({n_tasks} tasks)")

        # Link sequential sweeps using SLURM's afterany dependency condition
        if job_ids:
            dependency = "afterany:" + ":".join(job_ids)


if __name__ == "__main__":
    main()