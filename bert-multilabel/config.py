"""
Configuration Management & Path Resolvers.

Defines the central Config dataclass, default hyperparameter values, supported model mappings, 
grid loading routines, and command-line parsing logic.
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import yaml

# Target output categories
LABELS: tuple[str, ...] = (
    "Individual harm",
    "Group harm",
    "Self-enhancement",
    "Self-transcendence",
    "Relevance",
)

# Supported HuggingFace model backbones
MODELS: dict[str, str] = {
    "distilbert": "distilbert-base-uncased",
    "modernbert": "answerdotai/ModernBERT-base",
    "deberta_v3": "microsoft/deberta-v3-base",
}

VARIANTS: tuple[str, ...] = ("brief_plus_idea",)
PRECISIONS: tuple[str, ...] = ("fp32", "bf16")
POS_WEIGHTS: tuple[str, ...] = ("none", "auto")
ALL_LABELS = "all"

CONFIG_DIR = Path(__file__).parent
GRIDS: dict[str, Path] = {
    "multilabel": CONFIG_DIR / "grid_multilabel.yaml",
    "per_dim": CONFIG_DIR / "grid_per_dim.yaml",
}

# Standardized file and directory names
DONE_NAME = "done.json"
RESOLVED_CONFIG_NAME = "resolved_config.json"
METRICS_NAME = "metrics.json"
BEST_META_NAME = "best_meta.json"
BEST_DIR_NAME = "best"
LAST_CKPT_NAME = "last.pt"
SUMMARY_DIR_NAME = "summary"


def label_slug(label: str) -> str:
    """Convert human-readable label string to filesystem-safe key (e.g. 'Group harm' -> 'group_harm')."""
    return label.lower().replace(" ", "_").replace("-", "_")


@dataclass
class Config:
    """Runtime configuration container for fine-tuning runs."""

    experiment: str = "ethics"
    output_root: str = "results/bert-multilabel"
    labels: str = ALL_LABELS  # 'all' runs multilabel; passing a specific label name runs single-dim binary
    train_path: str = "data/classifier/ethics_training_set.csv"
    val_path: str = "data/classifier/ethics_valid_set.csv"
    test_path: str = "data/classifier/ethics_test_set.csv"
    text_column: str = "Split_Ideas"
    context_column: str = "inference.brief_text"
    variant: str = "brief_plus_idea"
    model: str = "distilbert"
    max_length: int = 256
    learning_rate: float = 2e-5
    batch_size: int = 16
    eval_batch_size: int = 64
    epochs: int = 3
    warmup_ratio: float = 0.06
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    pos_weight: str = "none"
    precision: str = "fp32"
    seed: int = 1
    wandb: bool = True
    wandb_project: str = "ethics-multilabel"
    wandb_entity: str = ""
    keep_last: bool = False
    max_train_samples: int = 0  # Set >0 to truncate training set for fast debugging
    max_eval_samples: int = 0   # Set >0 to truncate validation set for fast debugging
    interrupt_at_step: int = 0  # Simulated interrupt step for testing SIGTERM handler

    @property
    def pretrained_id(self) -> str:
        return MODELS[self.model]

    @property
    def uses_context(self) -> bool:
        return True

    @property
    def sweep_type(self) -> str:
        return "multilabel" if self.labels == ALL_LABELS else "per_dim"

    @property
    def label_names(self) -> tuple[str, ...]:
        return LABELS if self.labels == ALL_LABELS else (self.labels,)


def validate(cfg: Config) -> None:
    """Ensure config fields contain valid, non-conflicting values prior to execution."""
    rules = [
        (cfg.labels == ALL_LABELS or cfg.labels in LABELS, f"labels must be 'all' or one of {LABELS}"),
        (cfg.variant in VARIANTS, f"variant must be one of {VARIANTS}"),
        (cfg.model in MODELS, f"model must be one of {tuple(MODELS)}"),
        (cfg.precision in PRECISIONS, f"precision must be one of {PRECISIONS}"),
        (cfg.pos_weight in POS_WEIGHTS, f"pos_weight must be one of {POS_WEIGHTS}"),
        (0 < cfg.learning_rate < 1, "learning_rate must be in (0, 1)"),
        (cfg.batch_size >= 1 and cfg.eval_batch_size >= 1 and cfg.epochs >= 1, "batch sizes and epochs must be >= 1"),
        (0 <= cfg.warmup_ratio < 1, "warmup_ratio must be in [0, 1)"),
        (cfg.max_length >= 8, "max_length must be >= 8"),
        ("/" not in cfg.experiment and ".." not in cfg.experiment, "experiment must not contain '/' or '..'"),
    ]
    errors = [msg for valid, msg in rules if not valid]
    if errors:
        raise ValueError("Invalid configuration parameters:\n" + "\n".join(errors))


def hp_slug(cfg: Config) -> str:
    """Generate a unique string descriptor encoding model hyperparameters."""
    return (
        f"lr{cfg.learning_rate:g}_bs{cfg.batch_size}_ep{cfg.epochs}"
        f"_wu{cfg.warmup_ratio:g}_wd{cfg.weight_decay:g}_ml{cfg.max_length}"
        f"_pw-{cfg.pos_weight}_{cfg.precision}"
    )


def group_name(cfg: Config) -> str:
    return f"{cfg.sweep_type}-{label_slug(cfg.labels)}-{cfg.variant}-{cfg.model}-{hp_slug(cfg)}"


def run_name(cfg: Config) -> str:
    return f"{group_name(cfg)}-s{cfg.seed}"


def relative_run_path(cfg: Config) -> Path:
    """Build structured subfolder hierarchy for outputs."""
    return (
        Path(cfg.experiment)
        / cfg.sweep_type
        / label_slug(cfg.labels)
        / cfg.variant
        / cfg.model
        / hp_slug(cfg)
        / f"seed_{cfg.seed}"
    )


def run_dir(cfg: Config) -> Path:
    return Path(cfg.output_root) / relative_run_path(cfg)


def summary_dir(output_root: str, experiment: str) -> Path:
    return Path(output_root) / experiment / SUMMARY_DIR_NAME


def load_grid(path: str | Path) -> list[dict[str, Any]]:
    """Parse a YAML grid file and return the Cartesian product of parameter options."""
    with Path(path).open(encoding="utf-8") as f:
        axes = yaml.safe_load(f) or {}

    defaults = asdict(Config())
    unknown = set(axes) - set(defaults)
    if unknown:
        raise ValueError(f"Grid file contains unrecognized keys: {sorted(unknown)}")

    names = list(axes)
    casted = [[type(defaults[k])(v) for v in axes[k]] for k in names]
    return [dict(zip(names, combo)) for combo in itertools.product(*casted)]


def parse_only(only: list[str]) -> dict[str, str]:
    """Parse list of key=value filter options into a key-value dictionary."""
    known = {f.name for f in fields(Config)}
    parsed = {}
    for item in only:
        key, sep, val = item.partition("=")
        if not sep or key not in known:
            raise SystemExit(f"--only argument expects format <config_field>=<value>, got {item!r}")
        parsed[key] = val
    return parsed


def sweep_points(grid_path: str | Path, only: list[str] | None = None) -> list[dict[str, Any]]:
    """Get filtered grid points matching all specified key=value constraints."""
    wanted = parse_only(only or [])
    return [p for p in load_grid(grid_path) if all(str(p.get(k)) == v for k, v in wanted.items())]


def sweep_config(base: Config, index: int, grid_path: str | Path, only: list[str] | None = None) -> Config:
    """Instantiate a Config corresponding to index `index` in the filtered hyperparameter grid."""
    points = sweep_points(grid_path, only)
    if not 0 <= index < len(points):
        raise SystemExit(f"--sweep-index {index} is out of bounds (0..{len(points) - 1})")
    cfg = replace(base, **points[index])
    validate(cfg)
    return cfg


def build_parser() -> argparse.ArgumentParser:
    """Construct argument parser for train.py dynamically from Config fields."""
    parser = argparse.ArgumentParser(
        prog="python train.py",
        description="Train fine-tuned encoder models on ethics classification tasks.",
        allow_abbrev=False,
    )
    choices = {"variant": VARIANTS, "model": tuple(MODELS), "precision": PRECISIONS, "pos_weight": POS_WEIGHTS}
    
    for f in fields(Config):
        flag = f"--{f.name.replace('_', '-')}"
        if isinstance(f.default, bool):
            parser.add_argument(flag, dest=f.name, action=argparse.BooleanOptionalAction, default=None)
        else:
            parser.add_argument(flag, dest=f.name, type=type(f.default), choices=choices.get(f.name), default=None)

    parser.add_argument("--sweep-index", type=int, default=None, help="Index of sweep run when executing under SLURM")
    parser.add_argument("--grid", default="multilabel", help="Grid YAML file name or key")
    parser.add_argument("--only", action="append", default=[], help="Filter grid by key=value pair")
    parser.add_argument("--list-sweep", action="store_true", help="Display all tasks in grid and exit")
    return parser


def parse_cli(argv: list[str] | None = None) -> tuple[Config, argparse.Namespace]:
    """Parse command line flags into a Config instance and raw Namespace."""
    args = build_parser().parse_args(argv)
    overrides = {f.name: getattr(args, f.name) for f in fields(Config) if getattr(args, f.name) is not None}
    cfg = replace(Config(), **overrides)
    validate(cfg)
    args.grid = GRIDS.get(args.grid, args.grid)
    return cfg, args


def config_to_dict(cfg: Config) -> dict[str, Any]:
    payload = asdict(cfg)
    payload["pretrained_id"] = cfg.pretrained_id
    return payload


def config_from_dict(payload: dict[str, Any]) -> Config:
    known = {f.name for f in fields(Config)}
    return Config(**{k: v for k, v in payload.items() if k in known})


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Safely write JSON using atomic write-and-replace strategy."""
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)