"""Offline preprocessing pipeline per ARCHITECTURE.md (Sections 3 & 4.2).

Converts raw dataset files under ``data/raw/<dataset>/`` into standardized
``train.csv``, ``dev.csv``, ``test.csv`` and ``meta.json`` under
``data/processed/<dataset>/``.

Usage:
    python src/preprocess.py --dataset vsmec --segment
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

_URL_RE = re.compile(r"(?:https?://\S+|www\.\S+)", flags=re.IGNORECASE)
_MENTION_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_.]+")
_REPEAT_LETTER_RE = re.compile(r"([^\W\d_])\1{2,}")
_WHITESPACE_RE = re.compile(r"\s+")

DATASET_SPECS: dict[str, dict[str, Any]] = {
    "vsmec": {
        "task": "emotion_7",
        "label_names": [
            "Enjoyment",
            "Disgust",
            "Sadness",
            "Fear",
            "Anger",
            "Surprise",
            "Other",
        ],
    },
    "vsfc_sentiment": {
        "task": "sentiment_3",
        "label_names": ["negative", "neutral", "positive"],
    },
}


def clean_text(text: str, keep_emoji: bool = True) -> str:
    """Clean social-media Vietnamese text without destroying sentiment cues.

    Args:
        text: Raw input string.
        keep_emoji: Whether to preserve emojis (recommended for emotion tasks).

    Returns:
        Normalized text string (NFC, URL -> ``http``, mention -> ``@user``,
        repeated letters >= 3 collapsed to 1, whitespace normalized).
    """
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    out = unicodedata.normalize("NFC", text)
    out = _URL_RE.sub("http", out)
    out = _MENTION_RE.sub("@user", out)
    out = _REPEAT_LETTER_RE.sub(r"\1", out)
    if not keep_emoji:
        out = "".join(
            ch for ch in out if unicodedata.category(ch) not in {"So", "Cs"}
        )
    return _WHITESPACE_RE.sub(" ", out).strip()


def _read_tabular(path: Path) -> pd.DataFrame:
    """Read ``.parquet``, ``.csv``, ``.xlsx``, ``.json``, or ``.jsonl``."""
    ext = path.suffix.lower()
    if ext == ".parquet":
        return pd.read_parquet(path)
    if ext == ".csv":
        return pd.read_csv(path)
    if ext == ".xlsx":
        return pd.read_excel(path)
    if ext == ".jsonl":
        return pd.read_json(path, lines=True)
    if ext == ".json":
        try:
            return pd.read_json(path)
        except ValueError:
            return pd.read_json(path, lines=True)
    raise ValueError(f"Unsupported file format: {path}")


def _normalize_split(value: Any) -> str:
    """Map raw split names to ``train``, ``dev``, or ``test``."""
    raw = str(value).strip().lower()
    if raw in {"train", "training"}:
        return "train"
    if raw in {"dev", "val", "valid", "validation"}:
        return "dev"
    if raw in {"test", "testing"}:
        return "test"
    raise ValueError(f"Unrecognized split: {value!r}")


def _infer_split_from_path(path: Path) -> str | None:
    """Infer split name from filename or parent folder."""
    tokens = f"{path.parent.name}_{path.stem}".lower()
    if "train" in tokens:
        return "train"
    if any(k in tokens for k in ("dev", "valid", "validation", "val")):
        return "dev"
    if "test" in tokens:
        return "test"
    return None


def _find_col(columns: list[str], candidates: tuple[str, ...]) -> str:
    """Return the first matching column name (case-insensitive)."""
    lookup = {c.strip().lower(): c for c in columns}
    for cand in candidates:
        if cand in lookup:
            return lookup[cand]
    raise ValueError(f"None of {candidates} found in columns {columns}.")


def _map_label_name(value: Any, label_names: list[str]) -> str:
    """Map an integer index or case-insensitive string to canonical label."""
    if pd.isna(value):
        raise ValueError("Encountered missing label value.")

    if isinstance(value, (int, np.integer)) or (
        isinstance(value, (float, np.floating)) and float(value).is_integer()
    ):
        idx = int(value)
        if 0 <= idx < len(label_names):
            return label_names[idx]
        raise ValueError(f"Label index out of range: {idx}")

    text_val = str(value).strip()
    if text_val.isdigit():
        idx = int(text_val)
        if 0 <= idx < len(label_names):
            return label_names[idx]
        raise ValueError(f"Label index out of range: {idx}")

    lookup = {name.lower(): name for name in label_names}
    canonical = lookup.get(text_val.lower())
    if canonical is None:
        raise ValueError(f"Unknown label {value!r}; expected {label_names}.")
    return canonical


def load_vsmec(raw_dir: Path) -> pd.DataFrame:
    """Load UIT-VSMEC raw files into contract ``[text, label_name, split]``.

    Args:
        raw_dir: Directory containing raw VSMEC files.

    Returns:
        DataFrame with columns ``["text", "label_name", "split"]``.
    """
    exts = (".parquet", ".csv", ".xlsx", ".json", ".jsonl")
    files = sorted(
        p
        for p in raw_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in exts
        and ".cache" not in p.parts
    )
    if not files:
        raise FileNotFoundError(f"No raw data files found in {raw_dir}.")

    label_names = DATASET_SPECS["vsmec"]["label_names"]
    frames: list[pd.DataFrame] = []
    for path in files:
        df = _read_tabular(path)
        if df.empty:
            continue

        cols = list(df.columns)
        text_col = _find_col(cols, ("sentence", "text", "raw_text", "comment"))
        label_col = _find_col(cols, ("emotion", "label_name", "label"))

        lower_cols = {c.strip().lower(): c for c in cols}
        split_col = next(
            (lower_cols[c] for c in ("split", "subset") if c in lower_cols),
            None,
        )
        if split_col is not None:
            splits = df[split_col].map(_normalize_split)
        else:
            inferred = _infer_split_from_path(path)
            if inferred is None:
                continue
            splits = pd.Series([inferred] * len(df), index=df.index)

        frames.append(
            pd.DataFrame(
                {
                    "text": df[text_col],
                    "label_name": df[label_col].map(
                        lambda v: _map_label_name(v, label_names)
                    ),
                    "split": splits,
                }
            )
        )

    if not frames:
        raise RuntimeError(f"No valid VSMEC records loaded from {raw_dir}.")
    return pd.concat(frames, ignore_index=True)[["text", "label_name", "split"]]


def load_vsfc_sentiment(raw_dir: Path) -> pd.DataFrame:
    """Load UIT-VSFC (sentiment task) into ``[text, label_name, split]``.

    Supports both official ``sents.txt``/``sentiments.txt`` folders and
    tabular files (``.parquet``, ``.csv``, ``.xlsx``, ``.json``, ``.jsonl``).

    Args:
        raw_dir: Directory containing raw VSFC files.

    Returns:
        DataFrame with columns ``["text", "label_name", "split"]``.
    """
    label_names = DATASET_SPECS["vsfc_sentiment"]["label_names"]
    frames: list[pd.DataFrame] = []

    for split_dir_name, split_name in (
        ("train", "train"),
        ("dev", "dev"),
        ("valid", "dev"),
        ("test", "test"),
    ):
        sents_file = raw_dir / split_dir_name / "sents.txt"
        labels_file = raw_dir / split_dir_name / "sentiments.txt"
        if sents_file.is_file() and labels_file.is_file():
            sents = sents_file.read_text(encoding="utf-8").splitlines()
            labels = labels_file.read_text(encoding="utf-8").splitlines()
            if len(sents) != len(labels):
                raise ValueError(
                    f"Mismatched line counts in {split_dir_name}: "
                    f"{len(sents)} vs {len(labels)}"
                )
            frames.append(
                pd.DataFrame(
                    {
                        "text": sents,
                        "label_name": [
                            _map_label_name(v, label_names) for v in labels
                        ],
                        "split": split_name,
                    }
                )
            )

    if frames:
        return pd.concat(frames, ignore_index=True)[
            ["text", "label_name", "split"]
        ]

    exts = (".parquet", ".csv", ".xlsx", ".json", ".jsonl")
    files = sorted(
        p
        for p in raw_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in exts
        and ".cache" not in p.parts
    )
    if not files:
        raise FileNotFoundError(f"No raw VSFC files found in {raw_dir}.")

    for path in files:
        df = _read_tabular(path)
        if df.empty:
            continue
        cols = list(df.columns)
        text_col = _find_col(cols, ("sentence", "text", "sents", "comment"))
        label_col = _find_col(cols, ("sentiment", "label_name", "label"))
        inferred = _infer_split_from_path(path)
        if inferred is None:
            continue
        frames.append(
            pd.DataFrame(
                {
                    "text": df[text_col],
                    "label_name": df[label_col].map(
                        lambda v: _map_label_name(v, label_names)
                    ),
                    "split": inferred,
                }
            )
        )

    if not frames:
        raise RuntimeError(f"No valid VSFC records loaded from {raw_dir}.")
    return pd.concat(frames, ignore_index=True)[["text", "label_name", "split"]]


LOADERS: dict[str, Callable[[Path], pd.DataFrame]] = {
    "vsmec": load_vsmec,
    "vsfc_sentiment": load_vsfc_sentiment,
}


def standardize(
    df: pd.DataFrame,
    label_names: list[str],
    seed: int = 42,
    dev_ratio: float = 0.1,
    keep_emoji: bool = True,
) -> dict[str, pd.DataFrame]:
    """Clean text, validate non-empty rows, encode labels, split dev if absent.

    Args:
        df: Raw DataFrame with columns ``["text", "label_name", "split"]``.
        label_names: Ordered class names defining label ids ``0..C-1``.
        seed: Random seed if stratified dev split is created from train.
        dev_ratio: Fraction of train used for dev when dev split is absent.
        keep_emoji: Passed to ``clean_text``.

    Returns:
        Dict mapping ``"train"``, ``"dev"``, ``"test"`` to DataFrames with
        columns ``["id", "text", "label"]``.
    """
    label2id = {name: idx for idx, name in enumerate(label_names)}
    work = df[["text", "label_name", "split"]].copy()
    work["split"] = work["split"].map(_normalize_split)
    work["text"] = work["text"].map(
        lambda s: clean_text(s, keep_emoji=keep_emoji)
    )
    work["label"] = work["label_name"].map(label2id)
    if work["label"].isna().any():
        bad = sorted(set(work.loc[work["label"].isna(), "label_name"]))
        raise ValueError(f"Unmapped label names: {bad}")
    work["label"] = work["label"].astype(int)

    splits: dict[str, pd.DataFrame] = {}
    for split_name in ("train", "dev", "test"):
        sub = work[work["split"] == split_name].copy()
        empty_mask = sub["text"].str.len() == 0
        n_empty = int(empty_mask.sum())
        if n_empty > 0:
            if split_name == "test":
                raise ValueError(
                    f"Test split has {n_empty} empty rows after cleaning."
                )
            print(f"[preprocess] Dropped {n_empty} empty rows in {split_name}.")
            sub = sub[~empty_mask].copy()
        splits[split_name] = sub[["text", "label"]].reset_index(drop=True)

    if splits["train"].empty:
        raise ValueError("Train split is empty after standardization.")

    if splits["dev"].empty:
        print(
            f"[preprocess] No dev split found; stratified split from train "
            f"(dev_ratio={dev_ratio}, seed={seed})."
        )
        train_df, dev_df = train_test_split(
            splits["train"],
            test_size=dev_ratio,
            stratify=splits["train"]["label"],
            random_state=seed,
        )
        splits["train"] = train_df.reset_index(drop=True)
        splits["dev"] = dev_df.reset_index(drop=True)

    for split_name, sub in splits.items():
        sub.insert(0, "id", [f"{split_name}_{i}" for i in range(len(sub))])

    return splits


def leakage_report(splits: dict[str, pd.DataFrame]) -> dict[str, int]:
    """Count exact-duplicate ``text`` overlaps across splits without deleting.

    Args:
        splits: Standardized ``train``, ``dev``, ``test`` DataFrames.

    Returns:
        Dict with keys ``train_test``, ``train_dev``, ``dev_test``.
    """
    train_set = set(splits["train"]["text"])
    dev_set = set(splits["dev"]["text"])
    test_set = set(splits["test"]["text"])
    return {
        "train_test": len(train_set & test_set),
        "train_dev": len(train_set & dev_set),
        "dev_test": len(dev_set & test_set),
    }


def segment(splits: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Generate ``text_seg`` column using ``underthesea.word_tokenize``.

    Args:
        splits: Standardized ``train``, ``dev``, ``test`` DataFrames.

    Returns:
        Updated splits dict with ``text_seg`` inserted after ``text``.
    """
    from underthesea import word_tokenize

    def _seg_one(text: str) -> str:
        stripped = text.strip()
        if not stripped:
            return ""
        return _WHITESPACE_RE.sub(" ", word_tokenize(stripped, format="text")).strip()

    for split_name, df in splits.items():
        seg_col = df["text"].map(_seg_one)
        out = df.copy()
        out.insert(2, "text_seg", seg_col)
        splits[split_name] = out
    return splits


def write_outputs(
    dataset: str,
    splits: dict[str, pd.DataFrame],
    out_dir: Path,
    label_names: list[str],
    task: str,
    leakage: dict[str, int],
    segmented: bool,
    keep_emoji: bool,
) -> dict[str, Any]:
    """Write standardized ``train/dev/test.csv`` and ``meta.json``.

    Args:
        dataset: Dataset name.
        splits: Standardized splits dict.
        out_dir: Target output directory (e.g., ``data/processed/vsmec``).
        label_names: Ordered list of class names.
        task: Task identifier (e.g., ``emotion_7``).
        leakage: Exact-duplicate overlap counts from ``leakage_report``.
        segmented: Whether ``text_seg`` was generated.
        keep_emoji: Whether emojis were preserved during cleaning.

    Returns:
        Metadata dictionary written to ``meta.json``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["id", "text", "text_seg", "label"] if segmented else ["id", "text", "label"]

    for split_name in ("train", "dev", "test"):
        splits[split_name][cols].to_csv(
            out_dir / f"{split_name}.csv", index=False, encoding="utf-8"
        )

    train_df = splits["train"]
    counts_raw = train_df["label"].value_counts().to_dict()
    train_label_counts = {
        name: int(counts_raw.get(idx, 0)) for idx, name in enumerate(label_names)
    }
    nonzero_counts = [c for c in train_label_counts.values() if c > 0]
    imbalance_ratio = (
        round(max(nonzero_counts) / min(nonzero_counts), 2)
        if nonzero_counts
        else 0.0
    )

    word_lens = np.array(
        [len(t.split()) for t in train_df["text"]], dtype=np.int64
    )
    meta: dict[str, Any] = {
        "name": dataset,
        "task": task,
        "num_labels": len(label_names),
        "label_names": label_names,
        "sizes": {k: int(len(splits[k])) for k in ("train", "dev", "test")},
        "train_label_counts": train_label_counts,
        "imbalance_ratio": imbalance_ratio,
        "text_len_words": {
            "mean": round(float(word_lens.mean()), 2) if len(word_lens) else 0.0,
            "p95": int(np.percentile(word_lens, 95)) if len(word_lens) else 0,
            "p99": int(np.percentile(word_lens, 99)) if len(word_lens) else 0,
        },
        "leakage_exact_dupes": leakage,
        "preprocess": {"segmented": segmented, "keep_emoji": keep_emoji},
    }

    with (out_dir / "meta.json").open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=False)

    return meta


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for offline preprocessing."""
    parser = argparse.ArgumentParser(
        description="Preprocess raw dataset into standard CSVs + meta.json."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=sorted(LOADERS.keys()),
        help="Dataset name registered in LOADERS.",
    )
    parser.add_argument(
        "--raw_dir",
        type=Path,
        default=Path("data/raw"),
        help="Root raw data directory (reads <raw_dir>/<dataset>).",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("data/processed"),
        help="Root processed directory (writes <out_dir>/<dataset>).",
    )
    parser.add_argument(
        "--segment",
        action="store_true",
        help="Generate word-segmented text_seg column for PhoBERT.",
    )
    parser.add_argument(
        "--drop_emoji",
        action="store_true",
        help="Strip emoji symbols (default: keep emojis).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed when splitting dev from train.",
    )
    parser.add_argument(
        "--dev_ratio",
        type=float,
        default=0.1,
        help="Dev split ratio if dataset lacks a dev split.",
    )
    return parser.parse_args()


def main() -> None:
    """Run offline preprocessing CLI."""
    args = parse_args()
    spec = DATASET_SPECS[args.dataset]
    raw_path = args.raw_dir / args.dataset
    if not raw_path.exists():
        raw_path = args.raw_dir
    out_path = args.out_dir / args.dataset
    keep_emoji = not args.drop_emoji

    raw_df = LOADERS[args.dataset](raw_path)
    splits = standardize(
        raw_df,
        label_names=spec["label_names"],
        seed=args.seed,
        dev_ratio=args.dev_ratio,
        keep_emoji=keep_emoji,
    )
    leakage = leakage_report(splits)
    if args.segment:
        splits = segment(splits)

    meta = write_outputs(
        dataset=args.dataset,
        splits=splits,
        out_dir=out_path,
        label_names=spec["label_names"],
        task=spec["task"],
        leakage=leakage,
        segmented=args.segment,
        keep_emoji=keep_emoji,
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
