"""Data preprocessing package for Vietnamese short-text classification."""

from __future__ import annotations

from typing import Any

from src.data.text_cleaner import clean_text, segment_text

__all__: list[str] = [
    "DATASET_REGISTRY",
    "clean_text",
    "register_dataset",
    "run_pipeline",
    "segment_text",
]


def __getattr__(name: str) -> Any:
    """Lazily expose preprocess symbols to avoid runpy import warnings."""
    if name in {"DATASET_REGISTRY", "register_dataset", "run_pipeline"}:
        from src.data import preprocess

        return getattr(preprocess, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
