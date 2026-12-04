"""Turn classifier logits into the JSON shape used by the CLI and the API."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from mental_health.labels import DISPLAY_NAMES


def softmax(logits: Sequence[float]) -> list[float]:
    if len(logits) == 0:
        raise ValueError("logits are empty")
    peak = max(float(value) for value in logits)
    shifted = [math.exp(float(value) - peak) for value in logits]
    total = sum(shifted)
    return [value / total for value in shifted]


def normalize_id2label(id2label: Mapping) -> dict[int, str]:
    return {int(key): str(value) for key, value in id2label.items()}


def prediction_from_logits(logits: Sequence[float], id2label: Mapping) -> dict:
    labels = normalize_id2label(id2label)
    probabilities = softmax(logits)
    if len(probabilities) != len(labels):
        raise ValueError(
            f"Got {len(probabilities)} scores for {len(labels)} labels."
        )
    missing = [index for index in range(len(probabilities)) if index not in labels]
    if missing:
        raise ValueError(f"id2label is missing indexes {missing}.")

    predicted_index = max(range(len(probabilities)), key=probabilities.__getitem__)
    label_id = labels[predicted_index]
    named = {
        DISPLAY_NAMES.get(labels[index], labels[index]): float(probabilities[index])
        for index in range(len(probabilities))
    }
    return {
        "label": DISPLAY_NAMES.get(label_id, label_id),
        "label_id": label_id,
        "confidence": float(probabilities[predicted_index]),
        "probabilities": named,
    }
