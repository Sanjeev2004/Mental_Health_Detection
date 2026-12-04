"""Load the Kaggle CSV and reproduce the notebook's stratified split."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from mental_health.constants import DATASET_URL
from mental_health.labels import LABEL2ID, map_raw_label

TEXT_CANDIDATES = ("statement", "Statement", "text", "Text")
LABEL_CANDIDATES = ("status", "Status", "Mental Health Status", "label", "Label")


def load_raw_csv(path: str | Path) -> pd.DataFrame:
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"No CSV at {csv_path}. Download '{DATASET_URL}' "
            "and pass the file path. The training CSV is gitignored."
        )
    return pd.read_csv(csv_path)


def resolve_column(frame: pd.DataFrame, explicit: Optional[str], candidates: tuple[str, ...], role: str) -> str:
    if explicit:
        if explicit not in frame.columns:
            raise ValueError(
                f"{role} column {explicit!r} is not in the CSV. "
                f"Columns: {list(frame.columns)}"
            )
        return explicit
    for name in candidates:
        if name in frame.columns:
            return name
    raise ValueError(
        f"Could not find a {role} column. Looked for {list(candidates)}. "
        f"Columns: {list(frame.columns)}"
    )


def prepare_frame(
    frame: pd.DataFrame,
    text_col: Optional[str] = None,
    label_col: Optional[str] = None,
) -> pd.DataFrame:
    """Keep rows whose status maps to the 3 classes. Add ``label`` 0/1/2."""
    text_name = resolve_column(frame, text_col, TEXT_CANDIDATES, "text")
    label_name = resolve_column(frame, label_col, LABEL_CANDIDATES, "label")
    prepared = frame.copy()
    prepared["mh_label_text"] = prepared[label_name].map(map_raw_label)
    prepared = prepared.dropna(subset=["mh_label_text", text_name]).reset_index(drop=True)
    prepared["label"] = prepared["mh_label_text"].map(LABEL2ID).astype(int)
    prepared = prepared.rename(columns={text_name: "statement"})
    return prepared[["statement", "mh_label_text", "label"]]


def split_train_val_test(
    frame: pd.DataFrame,
    test_size: float = 0.3,
    random_state: int = 42,
):
    """70/15/15 stratified split, matching the two ``train_test_split`` calls.

    ``test_size`` is the holdout fraction. That holdout is then split in half
    into validation and test, with ``random_state`` both times.
    """
    from sklearn.model_selection import train_test_split

    if "label" not in frame.columns:
        raise ValueError("frame must contain a numeric 'label' column. Call prepare_frame first.")
    train_df, holdout_df = train_test_split(
        frame,
        test_size=test_size,
        random_state=random_state,
        stratify=frame["label"],
    )
    val_df, test_df = train_test_split(
        holdout_df,
        test_size=0.5,
        random_state=random_state,
        stratify=holdout_df["label"],
    )
    return train_df, val_df, test_df
