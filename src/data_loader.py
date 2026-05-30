"""Load and normalize the Bitext customer support dataset."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_NAME = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
DATASET_SPLIT = "train"
DATA_CACHE_DIR = PROJECT_ROOT / "data" / "cache"

REQUIRED_COLUMNS = ("flags", "instruction", "category", "intent", "response")


def normalize_label(value: Any) -> str:
    """Return a lowercase snake_case label for tolerant matching."""

    text = str(value or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


@lru_cache(maxsize=1)
def load_customer_support_dataset(
    dataset_name: str = DATASET_NAME,
    split: str = DATASET_SPLIT,
    cache_dir: str | Path = DATA_CACHE_DIR,
) -> pd.DataFrame:
    """Load the Bitext dataset from Hugging Face and return a normalized DataFrame.

    The dataset is downloaded automatically on first run and reused from the local
    Hugging Face cache on later runs. The returned DataFrame includes normalized
    helper columns for category, intent, and full-text search.
    """

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(dataset_name, split=split, cache_dir=str(cache_path))
    df = dataset.to_pandas().reset_index(drop=True)

    missing_columns = set(REQUIRED_COLUMNS).difference(df.columns)
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing_columns)}"
        )

    for column in REQUIRED_COLUMNS:
        df[column] = df[column].fillna("").astype(str).str.strip()

    df["row_id"] = df.index.map(lambda value: f"bitext-{value}")
    df["category_normalized"] = df["category"].map(normalize_label)
    df["intent_normalized"] = df["intent"].map(normalize_label)
    df["search_text"] = (
        df["instruction"]
        + " "
        + df["response"]
        + " "
        + df["category"]
        + " "
        + df["intent"]
    ).str.lower()

    return df


def get_dataset_overview() -> dict[str, Any]:
    """Return basic dataset metadata for sanity checks and README examples."""

    df = load_customer_support_dataset()
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "categories": sorted(df["category"].unique().tolist()),
        "intents": sorted(df["intent"].unique().tolist()),
    }
