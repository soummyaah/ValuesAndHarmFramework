"""
Inference Pipeline.

Scores an unlabelled CSV file using a saved checkpoint (`best/` folder).
Extracts model configuration, decision thresholds, and tokenization parameters 
from the checkpoint's `meta.json`.

Usage:
  python infer.py --checkpoint results/.../best --input data/new_ideas.csv --context-column brief_text
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

import data as D
from train import autocast_for, load_model, predict


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python infer.py", allow_abbrev=False)
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint directory (containing meta.json)")
    parser.add_argument("--input", required=True, help="CSV file to run inference on")
    parser.add_argument("--output", default=None, help="Destination CSV path for inference output")
    parser.add_argument("--context-column", default=None, help="Brief text column name (defaults to meta.json column if omitted)")
    parser.add_argument("--text-column", default=None, help="Idea text column name (defaults to meta.json column if omitted)")
    parser.add_argument("--id-column", default=None, help="Optional primary key column from input CSV to copy to output")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit", type=int, default=0, help="Process only first N rows (0 = process entire file)")
    return parser.parse_args(argv)


def resolve_context(meta: dict, context_column: str | None, columns: pd.Index) -> str:
    """Validate context column required for brief_plus_idea input."""
    col = context_column or meta.get("context_column", "inference.brief_text")
    if col not in columns:
        raise SystemExit(f"Context column {col!r} not found in input CSV columns.")
    return col


def main(argv=None) -> None:
    args = parse_args(argv)
    best_dir = Path(args.checkpoint)
    meta = json.loads((best_dir / "meta.json").read_text(encoding="utf-8"))
    labels = tuple(meta["labels"])
    thresholds = np.asarray([meta["thresholds"][lbl] for lbl in labels])

    frame = pd.read_csv(args.input)
    if args.limit > 0:
        frame = frame.iloc[: args.limit]

    context = resolve_context(meta, args.context_column, frame.columns)
    texts = D.build_texts(frame, args.text_column or meta["text_column"], context)

    # Filter out blank inputs and sort non-empty rows by text length to minimize batch padding
    present_mask = np.array([t is not None for t in texts])
    order = sorted(np.flatnonzero(present_mask), key=lambda i: len(texts[i]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autocast, _ = autocast_for(meta["config"]["precision"], device)
    tokenizer = AutoTokenizer.from_pretrained(best_dir)
    model = load_model(str(best_dir), labels).to(device)

    # Run forward inference pass
    loader = D.make_loader([texts[i] for i in order], None, D.Collator(tokenizer, meta["max_length"]), args.batch_size)
    probs_sorted, _ = predict(model, loader, device, autocast)

    out = pd.DataFrame({"row_id": np.arange(len(frame))})
    if args.id_column:
        out[args.id_column] = frame[args.id_column].to_numpy()

    # Scatter model probabilities back to original CSV row positions
    probs = np.full((len(frame), len(labels)), np.nan)
    probs[order] = probs_sorted

    # Assign dimension probabilities and binary predictions using saved optimal thresholds
    for idx, name in enumerate(labels):
        out[f"{name}_prob"] = probs[:, idx]
        out[f"{name}_pred"] = pd.array(np.where(present_mask, probs[:, idx] >= thresholds[idx], pd.NA), dtype="Int64")

    output_path = Path(args.output) if args.output else best_dir.parent / "inference" / f"{Path(args.input).stem}.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)

    print(f"Scored {present_mask.sum()} non-blank rows ({(~present_mask).sum()} blank rows) -> {output_path}")


if __name__ == "__main__":
    main()