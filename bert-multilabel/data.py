"""
Data Pipeline & Batch Processing.

Handles dataset reading from CSV format, text formatting for contextual input (brief + idea), 
dynamic batch padding collators, and PyTorch DataLoader generation.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

TEXT_SEPARATOR = "\n\n"


@dataclass
class Split:
    """Container holding preprocessed dataset components."""
    texts: list[str]
    labels: np.ndarray   # Array of shape [N, num_labels] with binary values in {0.0, 1.0}
    row_ids: np.ndarray  # Original row indices [0..N-1]


def _clean_str(val: object) -> str | None:
    """Convert dataframe entry to string, returning None for missing or blank cells."""
    if pd.isna(val):
        return None
    s = str(val).strip()
    return s if s else None


def build_texts(frame: pd.DataFrame, text_column: str, context_column: str) -> list[str | None]:
    """
    Format contextual input prompts (brief + blank line + idea) for each row.
    """
    for col in (text_column, context_column):
        if col not in frame.columns:
            raise ValueError(f"Column '{col}' was not found in dataframe.")

    ideas = [_clean_str(v) for v in frame[text_column]]
    briefs = [_clean_str(v) for v in frame[context_column]]
    
    return [
        f"{brief}{TEXT_SEPARATOR}{idea}" if brief and idea else idea
        for idea, brief in zip(ideas, briefs)
    ]


def load_split(
    path: str,
    text_column: str,
    context_column: str,
    labels: tuple[str, ...],
    max_samples: int = 0,
) -> Split:
    """Load a dataset CSV file into a validated Split dataclass."""
    frame = pd.read_csv(path, nrows=max_samples if max_samples > 0 else None)
    
    missing_labels = [lbl for lbl in labels if lbl not in frame.columns]
    if missing_labels:
        raise ValueError(f"Missing expected label columns {missing_labels} in CSV file {path}")

    texts = build_texts(frame, text_column, context_column)
    blank_idx = [i for i, t in enumerate(texts) if t is None]
    if blank_idx:
        raise ValueError(f"{path}: Blank input text detected at row indices {blank_idx[:10]}")

    y = frame[list(labels)].to_numpy()
    if not np.isin(y, (0, 1)).all():
        raise ValueError(f"{path}: All label entries must be strictly 0 or 1.")

    return Split(texts=texts, labels=y.astype(np.float32), row_ids=np.arange(len(frame)))


class Collator:
    """Batch collator that applies tokenization, head truncation, and dynamic padding."""

    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch: list[tuple[str, np.ndarray | None]]) -> dict[str, torch.Tensor]:
        texts = [item[0] for item in batch]
        encoded = self.tokenizer(
            texts,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        )
        out = {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}
        if batch[0][1] is not None:
            out["labels"] = torch.from_numpy(np.stack([item[1] for item in batch]))
        return out


def make_loader(
    texts: list[str],
    labels: np.ndarray | None,
    collator: Collator,
    batch_size: int,
    shuffle_seed: int | None = None,
) -> DataLoader:
    """Build PyTorch DataLoader with optional seed for reproducible batch ordering."""
    items = list(zip(texts, labels if labels is not None else [None] * len(texts)))
    generator = None
    if shuffle_seed is not None:
        generator = torch.Generator().manual_seed(int(shuffle_seed))

    return DataLoader(
        items,
        batch_size=batch_size,
        shuffle=shuffle_seed is not None,
        generator=generator,
        collate_fn=collator,
        num_workers=0,
    )