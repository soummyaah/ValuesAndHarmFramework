"""Fast checks for config/sweep mapping, text building, metrics, and threshold tuning (no model weights).

Run alone (module names collide with bert-classifier/): pytest bert-multilabel/tests -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as C  # noqa: E402
import data as D  # noqa: E402
import launch  # noqa: E402
import metrics as M  # noqa: E402


def test_grid_sizes_and_unique_run_dirs():
    for sweep, expected in (("multilabel", 108), ("per_dim", 540)):
        points = C.load_grid(C.GRIDS[sweep])
        assert len(points) == expected
        paths = {C.relative_run_path(C.sweep_config(C.Config(), i, C.GRIDS[sweep])) for i in range(expected)}
        assert len(paths) == expected


def test_sweeps_do_not_collide():
    ml = {C.run_dir(C.sweep_config(C.Config(), i, C.GRIDS["multilabel"])) for i in range(108)}
    pd_ = {C.run_dir(C.sweep_config(C.Config(), i, C.GRIDS["per_dim"])) for i in range(540)}
    assert not ml & pd_


def test_launch_slices_cover_each_run_once():
    for sweep in C.GRIDS:
        launch.check_coverage(sweep, C.Config(), list(C.VARIANTS))
        launch.check_coverage(sweep, C.Config(), ["brief_plus_idea"])


def test_cli_flag_names_and_grid_override():
    cfg, args = C.parse_cli(["--sweep-index", "5", "--epochs", "1", "--no-wandb", "--grid", "per_dim", "--only", "model=deberta_v3"])
    assert args.sweep_index == 5 and cfg.epochs == 1 and cfg.wandb is False
    swept = C.sweep_config(cfg, 5, args.grid, args.only)
    assert swept.model == "deberta_v3" and swept.epochs == 1 and swept.sweep_type == "per_dim"
    with pytest.raises(SystemExit):
        C.parse_cli(["--sweep_index", "1"])  # underscore form is not a flag (old submit.sh bug)


def test_build_texts_matches_old_join_and_blank_ideas():
    frame = pd.DataFrame({"idea": ["a", "  ", "c"], "brief": ["B", "B", np.nan]})
    assert D.build_texts(frame, "idea", None) == ["a", None, "c"]
    assert D.build_texts(frame, "idea", "brief") == ["B\n\na", None, "c"]


def test_dimension_metrics_known_values():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.4, 0.6, 0.1])
    m = M.dimension_metrics(y, p, 0.5)
    assert m["f1_pos"] == pytest.approx(0.5) and m["f1_neg"] == pytest.approx(0.5)
    assert m["macro_f1"] == pytest.approx(0.5) and m["auroc"] == pytest.approx(0.75)
    assert m["pred_pos_rate"] == pytest.approx(0.5) and m["support_pos"] == 2


def test_auroc_none_for_single_class_and_always_otherwise():
    assert M.dimension_metrics(np.zeros(4), np.linspace(0, 1, 4), 0.5)["auroc"] is None
    balanced = M.dimension_metrics(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8]), 0.5)
    assert balanced["auroc"] == pytest.approx(1.0)


def test_tune_threshold_finds_separator_and_prefers_05_on_ties():
    y = np.array([0, 0, 1, 1])
    assert M.tune_threshold(y, np.array([0.1, 0.2, 0.3, 0.35])) in {0.21, 0.22, 0.23, 0.24, 0.25, 0.26, 0.27, 0.28, 0.29, 0.3}
    assert M.tune_threshold(y, np.array([0.0, 0.0, 1.0, 1.0])) == 0.5


def test_evaluate_aggregates():
    y = np.array([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=float)
    report = M.evaluate(y, y.copy(), [0.5, 0.5], ("a", "b"))
    assert report[M.HEADLINE] == 1.0 and report["micro_f1"] == 1.0 and report["mean_auroc"] == 1.0
