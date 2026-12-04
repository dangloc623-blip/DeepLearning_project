"""Unified, leakage-free data preprocessing pipeline with dataset registry."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, logging as transformers_logging

from src.data.text_cleaner import clean_text, segment_text

logger = logging.getLogger(__name__)

DatasetLoader = Callable[[Path], tuple[pd.DataFrame, dict[str, int]]]
DATASET_REGISTRY: dict[str, DatasetLoader] = {}

OUTPUT_COLUMNS: list[str] = [
    "raw_text",
    "text_clean",
    "text_seg",
    "label_name",
    "label",
]

VSMEC_LABELS: list[str] = [
    "Enjoyment",
    "Disgust",
    "Sadness",
    "Fear",
    "Anger",
    "Surprise",
    "Other",
]
VSMEC_LABEL2ID: dict[str, int] = {
    label: idx for idx, label in enumerate(VSMEC_LABELS)
}

TOKENIZER_SPECS: dict[str, str] = {
    "uitnlp/visobert": "text_clean",
    "vinai/phobert-base-v2": "text_seg",
}


def register_dataset(name: str) -> Callable[[DatasetLoader], DatasetLoader]:
    """Decorator to register a dataset loader by name.

    A registered loader must accept ``raw_dir: Path`` and return a tuple
    ``(df, label2id)``, where ``df`` contains columns
    ``["split", "raw_text", "label_name"]`` and ``label2id`` maps every
    label name to a contiguous integer in ``0..C-1``.
    """
    key = name.strip().lower()

    def decorator(func: DatasetLoader) -> DatasetLoader:
        DATASET_REGISTRY[key] = func
        return func

    return decorator


def _read_tabular_file(file_path: Path) -> pd.DataFrame:
    """Read a ``.parquet``, ``.csv``, ``.xlsx``, ``.json``, or ``.jsonl`` file."""
    suffix = file_path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(file_path)
    if suffix == ".csv":
        return pd.read_csv(file_path)
    if suffix == ".xlsx":
        return pd.read_excel(file_path)
    if suffix == ".jsonl":
        return pd.read_json(file_path, lines=True)
    if suffix == ".json":
        try:
            return pd.read_json(file_path)
        except ValueError:
            return pd.read_json(file_path, lines=True)
    raise ValueError(f"Unsupported file format: {file_path}")


def _infer_split_name(file_path: Path) -> str | None:
    """Infer standard split name (``train``, ``dev``, ``test``) from filename."""
    stem = file_path.stem.lower()
    if "train" in stem:
        return "train"
    if any(token in stem for token in ("dev", "valid", "validation", "val")):
        return "dev"
    if "test" in stem:
        return "test"
    return None


def _normalize_split_value(value: Any) -> str:
    """Normalize split strings to ``train``, ``dev``, or ``test``."""
    raw = str(value).strip().lower()
    if raw in {"train", "training"}:
        return "train"
    if raw in {"dev", "val", "valid", "validation"}:
        return "dev"
    if raw in {"test", "testing"}:
        return "test"
    raise ValueError(f"Unrecognized split name: {value!r}")


def _find_column(columns: list[str], candidates: tuple[str, ...]) -> str:
    """Find the first matching column name (case-insensitive)."""
    lower_map = {col.strip().lower(): col for col in columns}
    for candidate in candidates:
        if candidate in lower_map:
            return lower_map[candidate]
    raise ValueError(
        f"None of expected columns {candidates} found in {columns}."
    )


def _normalize_vsmec_label(value: Any) -> str:
    """Convert numeric (0..6) or string VSMEC label to canonical label name."""
    if pd.isna(value):
        raise ValueError("Encountered missing label in VSMEC dataset.")

    if isinstance(value, (int, np.integer)):
        idx = int(value)
        if 0 <= idx < len(VSMEC_LABELS):
            return VSMEC_LABELS[idx]
        raise ValueError(f"Numeric VSMEC label out of range: {idx}")

    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        idx = int(value)
        if 0 <= idx < len(VSMEC_LABELS):
            return VSMEC_LABELS[idx]
        raise ValueError(f"Numeric VSMEC label out of range: {idx}")

    text_val = str(value).strip()
    if text_val.isdigit():
        idx = int(text_val)
        if 0 <= idx < len(VSMEC_LABELS):
            return VSMEC_LABELS[idx]
        raise ValueError(f"Numeric string VSMEC label out of range: {idx}")

    lookup = {label.lower(): label for label in VSMEC_LABELS}
    canonical = lookup.get(text_val.lower())
    if canonical is None:
        raise ValueError(f"Unknown VSMEC label: {value!r}")
    return canonical


@register_dataset("vsmec")
def load_vsmec(raw_dir: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load UIT-VSMEC files (``.parquet``, ``.csv``, ``.xlsx``) from raw_dir.

    Supports both string emotion labels and integer labels ``0..6`` ordered as:
    ``Enjoyment``, ``Disgust``, ``Sadness``, ``Fear``, ``Anger``,
    ``Surprise``, ``Other``.
    """
    supported_exts = (".parquet", ".csv", ".xlsx", ".json", ".jsonl")
    files = sorted(
        path
        for path in raw_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in supported_exts
        and ".cache" not in path.parts
    )
    if not files:
        raise FileNotFoundError(
            "No .parquet, .csv, .xlsx, .json, or .jsonl files found under "
            f"{raw_dir}."
        )

    text_candidates = (
        "sentence",
        "raw_text",
        "text",
        "comment",
        "content",
        "review",
    )
    label_candidates = (
        "emotion",
        "label_name",
        "label",
        "labels",
        "sentiment",
    )
    split_candidates = ("split", "subset", "partition")

    frames: list[pd.DataFrame] = []
    for file_path in files:
        df = _read_tabular_file(file_path)
        if df.empty:
            continue

        cols = list(df.columns)
        text_col = _find_column(cols, text_candidates)
        label_col = _find_column(cols, label_candidates)

        lower_cols = {c.strip().lower(): c for c in cols}
        split_col = next(
            (lower_cols[c] for c in split_candidates if c in lower_cols),
            None,
        )

        if split_col is not None:
            splits = df[split_col].map(_normalize_split_value)
        else:
            inferred_split = _infer_split_name(file_path)
            if inferred_split is None:
                logger.warning(
                    "Skipping file without recognizable split: %s", file_path
                )
                continue
            splits = pd.Series(
                [inferred_split] * len(df), index=df.index, dtype="object"
            )

        subset = pd.DataFrame(
            {
                "split": splits,
                "raw_text": df[text_col],
                "label_name": df[label_col],
            }
        )
        subset = subset.dropna(subset=["raw_text", "label_name"]).copy()
        subset["raw_text"] = subset["raw_text"].astype(str)
        subset["label_name"] = subset["label_name"].map(_normalize_vsmec_label)
        frames.append(subset)

    if not frames:
        raise RuntimeError(f"Failed to load any valid records from {raw_dir}.")

    combined = pd.concat(frames, ignore_index=True)
    return combined[["split", "raw_text", "label_name"]], dict(VSMEC_LABEL2ID)


def compute_class_stats(
    labels: pd.Series,
    label2id: dict[str, int],
) -> tuple[dict[str, int], dict[str, float]]:
    """Compute per-class sample counts and balanced weights w_c = N / (C * N_c).

    Args:
        labels: Integer-encoded labels from a training split only.
        label2id: Canonical label-to-id mapping ordered by ``0..C-1``.

    Returns:
        Tuple of ``(class_counts, class_weights)`` keyed by label name.
    """
    ordered_labels = [
        name for name, _ in sorted(label2id.items(), key=lambda kv: kv[1])
    ]
    total_samples = int(len(labels))
    num_classes = len(ordered_labels)
    value_counts = labels.value_counts().to_dict()

    class_counts: dict[str, int] = {}
    class_weights: dict[str, float] = {}
    for label_name in ordered_labels:
        label_id = label2id[label_name]
        count = int(value_counts.get(label_id, 0))
        class_counts[label_name] = count
        if count > 0:
            weight = total_samples / (num_classes * count)
            class_weights[label_name] = round(float(weight), 6)
        else:
            class_weights[label_name] = 0.0

    return class_counts, class_weights


def compute_tokenizer_stats(
    train_df: pd.DataFrame,
    tokenizer_specs: dict[str, str],
) -> dict[str, dict[str, float | int]]:
    """Compute token length percentiles and ``<unk>`` rate on train split only.

    Args:
        train_df: Processed training DataFrame containing text columns.
        tokenizer_specs: Mapping from HuggingFace model name to column name.

    Returns:
        Nested dictionary of token length and unknown-token statistics.
    """
    prev_verbosity = transformers_logging.get_verbosity()
    transformers_logging.set_verbosity_error()
    stats: dict[str, dict[str, float | int]] = {}

    try:
        for model_name, text_column in tokenizer_specs.items():
            try:
                tokenizer = AutoTokenizer.from_pretrained(model_name)
            except OSError:
                tokenizer = AutoTokenizer.from_pretrained(
                    model_name, local_files_only=True
                )
            unk_token_id = tokenizer.unk_token_id
            texts = train_df[text_column].fillna("").astype(str).tolist()

            lengths: list[int] = []
            unk_count = 0
            total_tokens = 0

            for text in texts:
                token_ids: list[int] = tokenizer.encode(
                    text,
                    add_special_tokens=True,
                    truncation=False,
                )
                lengths.append(len(token_ids))
                total_tokens += len(token_ids)
                if unk_token_id is not None:
                    unk_count += sum(
                        1 for tid in token_ids if tid == unk_token_id
                    )

            length_array = np.asarray(lengths, dtype=np.int64)
            unk_rate = (
                (100.0 * unk_count / total_tokens) if total_tokens > 0 else 0.0
            )
            stats[model_name] = {
                "text_column": text_column,
                "p95_length": float(np.percentile(length_array, 95)),
                "p99_length": float(np.percentile(length_array, 99)),
                "max_length_observed": int(length_array.max())
                if len(length_array) > 0
                else 0,
                "unk_rate_percent": round(float(unk_rate), 4),
            }
    finally:
        transformers_logging.set_verbosity(prev_verbosity)

    return stats


def _validate_label2id(label2id: dict[str, int]) -> dict[str, int]:
    """Ensure label2id forms a contiguous ``0..C-1`` mapping."""
    ids = sorted(label2id.values())
    expected = list(range(len(label2id)))
    if ids != expected:
        raise ValueError(
            f"label2id values must be contiguous 0..C-1, got {ids}."
        )
    return dict(sorted(label2id.items(), key=lambda kv: kv[1]))


def run_pipeline(
    dataset: str,
    raw_dir: str | Path,
    out_dir: str | Path,
    seed: int = 42,
    dev_ratio: float = 0.1,
) -> dict[str, Any]:
    """Execute the unified preprocessing pipeline for any registered dataset.

    Produces fixed ``train.csv``, ``dev.csv``, ``test.csv`` splits and
    ``meta_info.json`` with train-only class weights and tokenizer statistics.
    """
    dataset_key = dataset.strip().lower()
    if dataset_key not in DATASET_REGISTRY:
        available = ", ".join(sorted(DATASET_REGISTRY))
        raise KeyError(
            f"Dataset {dataset!r} is not registered. Available: [{available}]"
        )

    raw_path = Path(raw_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    loader = DATASET_REGISTRY[dataset_key]
    raw_df, raw_label2id = loader(raw_path)
    label2id = _validate_label2id(raw_label2id)
    id2label: dict[str, str] = {
        str(idx): name for name, idx in label2id.items()
    }

    required_cols = {"split", "raw_text", "label_name"}
    missing_cols = required_cols - set(raw_df.columns)
    if missing_cols:
        raise ValueError(
            f"Loader for {dataset_key!r} missing required columns: "
            f"{sorted(missing_cols)}"
        )

    df = raw_df[["split", "raw_text", "label_name"]].copy()
    df["split"] = df["split"].map(_normalize_split_value)
    df["raw_text"] = df["raw_text"].astype(str)
    df["text_clean"] = df["raw_text"].map(clean_text)
    df["text_seg"] = df["text_clean"].map(segment_text)

    unmapped = set(df["label_name"].unique()) - set(label2id.keys())
    if unmapped:
        raise ValueError(f"Found labels not in label2id: {sorted(unmapped)}")
    df["label"] = df["label_name"].map(label2id).astype(int)

    train_df = df[df["split"] == "train"][OUTPUT_COLUMNS].reset_index(drop=True)
    dev_df = df[df["split"] == "dev"][OUTPUT_COLUMNS].reset_index(drop=True)
    test_df = df[df["split"] == "test"][OUTPUT_COLUMNS].reset_index(drop=True)

    if train_df.empty:
        raise ValueError("Train split is empty after loading dataset.")

    if dev_df.empty:
        logger.info(
            "No dev split found; creating stratified dev split (ratio=%.2f, "
            "seed=%d) from train.",
            dev_ratio,
            seed,
        )
        train_df, dev_df = train_test_split(
            train_df,
            test_size=dev_ratio,
            stratify=train_df["label"],
            random_state=seed,
        )
        train_df = train_df.reset_index(drop=True)
        dev_df = dev_df.reset_index(drop=True)

    train_df.to_csv(out_path / "train.csv", index=False, encoding="utf-8")
    dev_df.to_csv(out_path / "dev.csv", index=False, encoding="utf-8")
    test_df.to_csv(out_path / "test.csv", index=False, encoding="utf-8")

    train_class_counts, class_weights = compute_class_stats(
        train_df["label"], label2id
    )

    tokenizer_stats = compute_tokenizer_stats(train_df, TOKENIZER_SPECS)

    meta_info: dict[str, Any] = {
        "dataset": dataset_key,
        "seed": seed,
        "label2id": label2id,
        "id2label": id2label,
        "split_sizes": {
            "train": int(len(train_df)),
            "dev": int(len(dev_df)),
            "test": int(len(test_df)),
        },
        "train_class_counts": train_class_counts,
        "class_weights": class_weights,
        "tokenizer_stats": tokenizer_stats,
    }

    meta_path = out_path / "meta_info.json"
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(meta_info, handle, indent=2, ensure_ascii=False)

    logger.info("Preprocessing complete. Artifacts written to %s", out_path)
    return meta_info


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for preprocessing pipeline."""
    parser = argparse.ArgumentParser(
        description=(
            "Run unified text preprocessing pipeline for Vietnamese "
            "short-text classification datasets."
        )
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Registered dataset name (e.g., vsmec).",
    )
    parser.add_argument(
        "--raw_dir",
        type=Path,
        required=True,
        help="Directory containing raw dataset files.",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        required=True,
        help="Output directory for processed splits and metadata.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splitting (default: 42).",
    )
    return parser


def main() -> None:
    """CLI entrypoint."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = build_arg_parser().parse_args()
    run_pipeline(
        dataset=args.dataset,
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
