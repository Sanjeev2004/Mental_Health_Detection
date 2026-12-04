"""Accuracy and macro F1, the two scores the training notebook prints."""

from __future__ import annotations

from typing import Sequence

from mental_health.labels import ID2LABEL


def scores_from_predictions(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    from sklearn.metrics import accuracy_score, classification_report, f1_score

    labels = [0, 1, 2]
    names = [ID2LABEL[index] for index in labels]
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=names,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
        ),
        "report_text": report_text,
    }
