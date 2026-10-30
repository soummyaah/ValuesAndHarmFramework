"""Train one run (multi-label or per-dimension), select the best epoch on validation, score test.

Selection (best epoch, and later best hyperparameters in aggregate.py): validation
``mean_macro_f1`` computed with per-dimension thresholds tuned on validation at
that epoch. The thresholds of the selected epoch are stored with its weights and
applied unchanged to test. Test metrics at a fixed 0.5 threshold are reported too.

Lifecycle of one run:
  done.json present        -> skip.
  <run_dir>/last.pt found  -> resume (model, optimizer, scheduler, epoch, batch
                              position, RNG, W&B run id).
  SIGTERM                  -> save last.pt after the current step, requeue under SLURM, exit.
  completion               -> done.json, then last.pt is deleted; only best/ (weights, tokenizer,
                              meta.json with labels/thresholds/config) stays.

Usage: see README.md. ``python bert-multilabel/train.py --help`` lists all flags.
"""

from __future__ import annotations

import importlib.util
import json
import math
import netrc
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wandb
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import config as C
import data as D
import metrics as M

REPO_ROOT = Path(__file__).resolve().parents[1]
_STOP = {"requested": False}


def _on_sigterm(signum, frame) -> None:
    # Only set a flag: the loop checkpoints at the next step boundary.
    _STOP["requested"] = True
    print("SIGTERM received; will checkpoint after the current step.", flush=True)


def allow_import_without_torch_compile() -> None:
    """ModernBERT decorates methods with torch.compile at import time; this torch
    build lacks ``torch._thread_safe_fork`` so that import fails. Replace
    torch.compile with the identity only in that case (same shim as bert-classifier)."""
    if importlib.util.find_spec("torch._thread_safe_fork") is None:

        def compile_fallback(fn=None, *args, **kwargs):
            return fn if callable(fn) else (lambda inner: inner)

        torch.compile = compile_fallback


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def capture_rng() -> dict:
    rng = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        rng["cuda"] = torch.cuda.get_rng_state_all()
    return rng


def restore_rng(rng: dict) -> None:
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if torch.cuda.is_available() and "cuda" in rng:
        torch.cuda.set_rng_state_all(rng["cuda"])


def load_model(source: str, labels: tuple[str, ...]):
    """Sequence classifier with one logit per label. ``source``: Hub id or a saved best/ dir."""
    allow_import_without_torch_compile()
    return AutoModelForSequenceClassification.from_pretrained(
        source,
        num_labels=len(labels),
        problem_type="multi_label_classification",
        id2label=dict(enumerate(labels)),
        label2id={name: i for i, name in enumerate(labels)},
    )


def is_no_decay(name: str) -> bool:
    """Bias and norm parameters (same rule as bert-classifier/train.py ``_is_no_decay``)."""
    lowered = name.lower()
    if "bias" in lowered or any(m in lowered for m in ("layernorm", "layer_norm", "rmsnorm", "rms_norm")):
        return True
    return any(segment.lower().endswith("norm") for segment in name.split("."))


def build_optimizer(model, cfg: C.Config) -> torch.optim.Optimizer:
    """AdamW; bias and norm parameters get no weight decay."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (no_decay if is_no_decay(name) else decay).append(param)
    groups = [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg.learning_rate)


def autocast_for(precision: str, device: torch.device):
    """bf16 autocast only when asked for and supported; otherwise fp32."""
    if precision == "bf16" and device.type == "cuda" and torch.cuda.is_bf16_supported():
        return lambda: torch.autocast("cuda", dtype=torch.bfloat16), "bf16"
    return nullcontext, "fp32"


@torch.no_grad()
def predict(model, loader, device, autocast) -> tuple[np.ndarray, float | None]:
    """Sigmoid probabilities [N, D] and mean unweighted BCE (None without labels)."""
    model.eval()
    probs, losses, count = [], 0.0, 0
    for batch in loader:
        with autocast():
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits.float()
        if "labels" in batch:
            labels = batch["labels"].to(device)
            losses += float(torch.nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction="sum"))
            count += labels.numel()
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs), (losses / count if count else None)


def save_best(best_dir: Path, model, tokenizer, meta: dict) -> None:
    """Weights + tokenizer + meta.json, written to a temp dir then swapped in."""
    tmp = best_dir.with_name(best_dir.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp, safe_serialization=True)
    tokenizer.save_pretrained(tmp)
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(best_dir, ignore_errors=True)
    tmp.rename(best_dir)


def wandb_has_credentials() -> bool:
    if os.environ.get("WANDB_API_KEY"):
        return True
    try:
        return netrc.netrc().authenticators("api.wandb.ai") is not None
    except (FileNotFoundError, netrc.NetrcParseError):
        return False


def init_wandb(cfg: C.Config, run_id: str | None, rundir: Path):
    """Online if logged in, else offline (never blocks on a login prompt). Honors WANDB_MODE."""
    if not cfg.wandb:
        return None
    mode = None
    if "WANDB_MODE" not in os.environ and not wandb_has_credentials():
        print("W&B: no credentials found; logging offline (sync later with `wandb sync`).", flush=True)
        mode = "offline"
    run = wandb.init(
        project=cfg.wandb_project,
        entity=cfg.wandb_entity or None,
        group=C.group_name(cfg),
        name=C.run_name(cfg),
        tags=[cfg.sweep_type, C.label_slug(cfg.labels), cfg.variant, cfg.model],
        job_type=cfg.sweep_type,
        config={**C.config_to_dict(cfg), "run_dir": str(rundir), "slurm_job_id": os.environ.get("SLURM_JOB_ID")},
        id=run_id,
        resume="allow" if run_id else None,
        mode=mode,
    )
    # Explicit x-axis: wandb's internal step can run ahead of global_step after a resume.
    run.define_metric("trainer/global_step")
    run.define_metric("*", step_metric="trainer/global_step")
    return run


def git_provenance() -> dict:
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True).stdout.strip()

    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--", "bert-multilabel"))}


def write_predictions(path: Path, row_ids: np.ndarray, y: np.ndarray, probs: np.ndarray, thresholds: list[float], labels) -> None:
    frame = pd.DataFrame({"row_id": row_ids})
    for d, name in enumerate(labels):
        frame[f"{name}_true"] = y[:, d].astype(int)
        frame[f"{name}_prob"] = probs[:, d]
        frame[f"{name}_pred"] = (probs[:, d] >= thresholds[d]).astype(int)
    frame.to_csv(path, index=False)


def requeue_or_exit(run) -> None:
    if run is not None:
        run.mark_preempting()
        run.finish(exit_code=1)
    job_id = os.environ.get("SLURM_JOB_ID")
    if job_id:
        print(f"Requeueing SLURM job {job_id}", flush=True)
        subprocess.run(["scontrol", "requeue", job_id], check=False)
    sys.exit(0)


def train_run(cfg: C.Config) -> Path:
    """Train, select, evaluate one run. Returns its run dir. See module docstring."""
    rundir = C.run_dir(cfg)
    if (rundir / C.DONE_NAME).is_file():
        print(f"Done already, skipping: {rundir}", flush=True)
        return rundir
    rundir.mkdir(parents=True, exist_ok=True)
    last_path, best_dir = rundir / C.LAST_CKPT_NAME, rundir / C.BEST_DIR_NAME
    labels = cfg.label_names
    started = time.time()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autocast, precision_used = autocast_for(cfg.precision, device)
    seed_everything(cfg.seed)

    context = cfg.context_column if cfg.uses_context else None
    train = D.load_split(cfg.train_path, cfg.text_column, context, labels, cfg.max_train_samples)
    val = D.load_split(cfg.val_path, cfg.text_column, context, labels, cfg.max_eval_samples)
    test = D.load_split(cfg.test_path, cfg.text_column, context, labels, cfg.max_eval_samples)

    tokenizer = AutoTokenizer.from_pretrained(cfg.pretrained_id)
    model = load_model(cfg.pretrained_id, labels).to(device)
    hf_commit = getattr(model.config, "_commit_hash", None)
    collator = D.Collator(tokenizer, cfg.max_length)

    pos_weight = None
    if cfg.pos_weight == "auto":
        n_pos = train.labels.sum(axis=0)
        pos_weight = torch.tensor((len(train.labels) - n_pos) / np.maximum(n_pos, 1), dtype=torch.float32, device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    steps_per_epoch = math.ceil(len(train.texts) / cfg.batch_size)
    total_steps = cfg.epochs * steps_per_epoch
    optimizer = build_optimizer(model, cfg)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * cfg.warmup_ratio), total_steps)

    state = {"epoch": 0, "step_in_epoch": 0, "global_step": 0, "best_score": -1.0, "best_epoch": -1, "history": [], "wandb_run_id": None}
    if last_path.is_file():
        payload = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        state = payload["state"]
        restore_rng(payload["rng"])
        print(f"Resumed from {last_path}: epoch {state['epoch']}, step {state['global_step']}", flush=True)

    C.write_json(
        rundir / C.RESOLVED_CONFIG_NAME,
        {
            "config": C.config_to_dict(cfg),
            "sweep_type": cfg.sweep_type,
            "labels": list(labels),
            "precision_used": precision_used,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "hf_commit": hf_commit,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "versions": {"torch": torch.__version__, "transformers": sys.modules["transformers"].__version__},
            **git_provenance(),
        },
    )
    run = init_wandb(cfg, state["wandb_run_id"], rundir)
    if run is not None:
        state["wandb_run_id"] = run.id

    def save_last() -> None:
        tmp = last_path.with_name(last_path.name + ".tmp")
        torch.save(
            {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "state": state, "rng": capture_rng()},
            tmp,
        )
        tmp.replace(last_path)

    val_loader = D.make_loader(val.texts, val.labels, collator, cfg.eval_batch_size)
    for epoch in range(state["epoch"], cfg.epochs):
        model.train()
        # Shuffle order depends only on (seed, epoch), so a resumed epoch replays it.
        loader = D.make_loader(train.texts, train.labels, collator, cfg.batch_size, shuffle_seed=cfg.seed * 1000 + epoch)
        for index, batch in enumerate(loader):
            if index < state["step_in_epoch"]:
                continue
            with autocast():
                logits = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)).logits.float()
            loss = loss_fn(logits, batch["labels"].to(device))
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {state['global_step']}")
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm))
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            state["step_in_epoch"] = index + 1
            state["global_step"] += 1
            if run is not None:
                run.log(
                    {
                        "trainer/global_step": state["global_step"],
                        "train/loss": float(loss),
                        "train/lr": scheduler.get_last_lr()[0],
                        "train/grad_norm": grad_norm,
                        "train/epoch": epoch + state["step_in_epoch"] / steps_per_epoch,
                    }
                )
            simulated = cfg.interrupt_at_step and state["global_step"] == cfg.interrupt_at_step
            if _STOP["requested"] or simulated:
                save_last()
                print(f"Checkpointed at step {state['global_step']} ({'simulated interrupt' if simulated else 'SIGTERM'}).", flush=True)
                if simulated:
                    if run is not None:
                        run.finish(exit_code=1)
                    return rundir
                requeue_or_exit(run)

        probs, val_loss = predict(model, val_loader, device, autocast)
        thresholds = M.tune_thresholds(val.labels, probs)
        tuned = M.evaluate(val.labels, probs, thresholds, labels)
        fixed = M.evaluate(val.labels, probs, [0.5] * len(labels), labels)
        score = tuned[M.HEADLINE]
        state["history"].append({"epoch": epoch + 1, "val_loss": val_loss, "thresholds": thresholds, "tuned": tuned, "at_0.5": fixed})
        print(
            f"epoch {epoch + 1}/{cfg.epochs} val_loss {val_loss:.4f} | val mean macro-F1 tuned {score:.4f} "
            f"@0.5 {fixed[M.HEADLINE]:.4f} | thresholds {thresholds}",
            flush=True,
        )
        edges = M.edge_thresholds(thresholds, labels)
        if edges:
            print(f"WARNING: tuned threshold at grid edge (scores may have collapsed) for {edges}", flush=True)
        if run is not None:
            run.log({"trainer/global_step": state["global_step"], "epoch": epoch + 1, "val/loss": val_loss, **M.flatten_for_logging(tuned, "val/tuned"), **M.flatten_for_logging(fixed, "val/at05")})
        if score > state["best_score"]:
            state["best_score"], state["best_epoch"] = score, epoch + 1
            meta = {
                "labels": list(labels),
                "thresholds": dict(zip(labels, thresholds)),
                "sweep_type": cfg.sweep_type,
                "pretrained_id": cfg.pretrained_id,
                "hf_commit": hf_commit,
                "tokenizer": cfg.pretrained_id,
                "variant": cfg.variant,
                "text_column": cfg.text_column,
                "context_column": context,
                "text_separator": D.TEXT_SEPARATOR,
                "max_length": cfg.max_length,
                "epoch": epoch + 1,
                "selection_metric": "val mean_macro_f1 at tuned thresholds",
                "selection_value": score,
                "config": C.config_to_dict(cfg),
            }
            save_best(best_dir, model, tokenizer, meta)
            C.write_json(rundir / C.BEST_META_NAME, meta)
        state["epoch"], state["step_in_epoch"] = epoch + 1, 0
        save_last()
        if _STOP["requested"]:
            requeue_or_exit(run)

    # Test (and a clean val re-score) with the selected epoch's weights and thresholds.
    meta = json.loads((best_dir / "meta.json").read_text(encoding="utf-8"))
    thresholds = [meta["thresholds"][name] for name in labels]
    best_model = load_model(str(best_dir), labels).to(device)
    report = {}
    for split_name, split in (("val", val), ("test", test)):
        loader = D.make_loader(split.texts, split.labels, collator, cfg.eval_batch_size)
        probs, loss = predict(best_model, loader, device, autocast)
        report[split_name] = {
            "loss": loss,
            "tuned": M.evaluate(split.labels, probs, thresholds, labels),
            "at_0.5": M.evaluate(split.labels, probs, [0.5] * len(labels), labels),
        }
        write_predictions(rundir / f"predictions_{split_name}.csv", split.row_ids, split.labels, probs, thresholds, labels)
        print(M.format_report(report[split_name]["tuned"], f"\n[{split_name}] tuned thresholds, best epoch {meta['epoch']}"))
        print(M.format_report(report[split_name]["at_0.5"], f"[{split_name}] threshold 0.5"), flush=True)

    runtime = time.time() - started
    C.write_json(
        rundir / C.METRICS_NAME,
        {
            "config": C.config_to_dict(cfg),
            "sweep_type": cfg.sweep_type,
            "labels": list(labels),
            "selection": {"metric": meta["selection_metric"], "best_epoch": meta["epoch"], "value": meta["selection_value"]},
            "thresholds": meta["thresholds"],
            "val": report["val"],
            "test": report["test"],
            "history": state["history"],
            "precision_used": precision_used,
            "runtime_sec_this_attempt": runtime,
        },
    )
    if run is not None:
        run.log({"trainer/global_step": state["global_step"], **M.flatten_for_logging(report["test"]["tuned"], "test/tuned"), **M.flatten_for_logging(report["test"]["at_0.5"], "test/at05")})
        run.summary.update(
            {
                "best_epoch": meta["epoch"],
                "best/val_mean_macro_f1_tuned": meta["selection_value"],
                "best/test_mean_macro_f1_tuned": report["test"]["tuned"][M.HEADLINE],
                "best/test_mean_macro_f1_at05": report["test"]["at_0.5"][M.HEADLINE],
                "best/test_mean_auroc": report["test"]["tuned"]["mean_auroc"],
                "best/test_micro_f1_tuned": report["test"]["tuned"]["micro_f1"],
            }
        )
        run.finish()
    C.write_json(
        rundir / C.DONE_NAME,
        {
            "best_epoch": meta["epoch"],
            "val_mean_macro_f1_tuned": meta["selection_value"],
            "test_mean_macro_f1_tuned": report["test"]["tuned"][M.HEADLINE],
            "best_dir": str(best_dir),
            "runtime_sec_last_attempt": runtime,
        },
    )
    # Only after done.json: until then last.pt is what makes the run resumable.
    if not cfg.keep_last:
        slim_checkpoints(rundir)
    print(f"Finished in {runtime:.0f}s: {rundir}", flush=True)
    return rundir


def slim_checkpoints(rundir: Path) -> int:
    """Delete resume-only state of a finished run (last.pt, temp files, a stale best.tmp).

    Keeps best/ = weights + tokenizer + meta.json (no optimizer/scheduler/RNG).
    Returns bytes freed.
    """
    freed = 0
    for path in [rundir / C.LAST_CKPT_NAME, rundir / (C.LAST_CKPT_NAME + ".tmp")]:
        if path.is_file():
            freed += path.stat().st_size
            path.unlink()
    stale = rundir / (C.BEST_DIR_NAME + ".tmp")
    if stale.is_dir():
        freed += sum(f.stat().st_size for f in stale.rglob("*") if f.is_file())
        shutil.rmtree(stale)
    return freed


def main(argv: list[str] | None = None) -> None:
    cfg, args = C.parse_cli(argv)
    if args.list_sweep:
        points = C.sweep_points(args.grid, args.only)
        for index in range(len(points)):
            point_cfg = C.sweep_config(cfg, index, args.grid, args.only)
            done = (C.run_dir(point_cfg) / C.DONE_NAME).is_file()
            print(f"{index:4d}  {'done' if done else 'todo'}  {C.relative_run_path(point_cfg)}")
        print(f"{len(points)} points in {args.grid} with --only {args.only}")
        return
    if args.sweep_index is not None:
        cfg = C.sweep_config(cfg, args.sweep_index, args.grid, args.only)
    signal.signal(signal.SIGTERM, _on_sigterm)
    print(f"Run: {C.relative_run_path(cfg)}\nConfig: {json.dumps(C.config_to_dict(cfg))}", flush=True)
    train_run(cfg)


if __name__ == "__main__":
    main()
