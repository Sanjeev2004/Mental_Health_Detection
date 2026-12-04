"""Label map copied from the training notebook.

Raw strings that are not in ``RAW_TO_3CLASS`` are dropped. That includes
``bipolar`` and ``personality disorder``, which the notebook printed as raw
labels and then removed because they are absent from this map.
"""

from __future__ import annotations

import math
from typing import Optional

RAW_TO_3CLASS = {
    "normal": "normal",
    "supportive": "normal",
    "neutral": "normal",
    "anxiety": "stress_anxiety",
    "stress": "stress_anxiety",
    "anger": "stress_anxiety",
    "depression": "depressed",
    "suicidal": "depressed",
}

CLASSES = ["normal", "stress_anxiety", "depressed"]
LABEL2ID = {name: index for index, name in enumerate(CLASSES)}
ID2LABEL = {index: name for name, index in LABEL2ID.items()}

DISPLAY_NAMES = {
    "normal": "Normal",
    "stress_anxiety": "Stress/Anxiety",
    "depressed": "Depressed",
}


def map_raw_label(value) -> Optional[str]:
    """Map one dataset status to a 3-class id, or None if it should be dropped."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    key = str(value).strip().lower()
    if key in {"", "nan", "none"}:
        return None
    return RAW_TO_3CLASS.get(key)
