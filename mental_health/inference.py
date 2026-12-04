"""Load DistilBERT weights and score one string.

PyTorch and Transformers are imported inside the load function so unit tests
can import this module without them.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

from mental_health.constants import DEFAULT_HUB_ID, LOCAL_MODEL_PARTS, MAX_LENGTH
from mental_health.labels import ID2LABEL
from mental_health.preprocess import clean_text
from mental_health.scoring import prediction_from_logits

WEIGHT_FILENAMES = ("model.safetensors", "pytorch_model.bin")


class ModelNotAvailableError(RuntimeError):
    """Raised when weights or the ML libraries cannot be loaded."""


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_local_dir() -> Path:
    return project_root().joinpath(*LOCAL_MODEL_PARTS)


def has_weights(path: Path) -> bool:
    return path.is_dir() and any((path / name).is_file() for name in WEIGHT_FILENAMES)


def _looks_like_local_path(value: str) -> bool:
    if value.startswith((".", "/", "~")) or "\\" in value:
        return True
    if len(value) > 2 and value[1] == ":":
        return True
    if Path(value).exists():
        return True
    # Hugging Face ids look like "owner/name" (exactly one slash).
    if value.count("/") == 1:
        return False
    return "/" in value


def resolve_model_source(explicit: Optional[str] = None) -> str:
    """Return a local directory that contains weights, or a Hugging Face id.

    Search order: ``explicit``, ``MH_MODEL_PATH``, the committed tokenizer
    directory if a weight file is there, then ``HUGGING_FACE_MODEL_ID``
    (default ``recklessme/mh_3class_distil_final``).
    """
    if explicit:
        if _looks_like_local_path(explicit):
            path = Path(explicit).expanduser()
            if not path.exists():
                raise ModelNotAvailableError(f"Model path does not exist: {path}")
            if not has_weights(path):
                raise ModelNotAvailableError(
                    f"{path} has no model.safetensors or pytorch_model.bin. "
                    f"The tokenizer files in git are not the weights. Set "
                    f"HUGGING_FACE_MODEL_ID or download the weights "
                    f"(default hub id: {DEFAULT_HUB_ID})."
                )
            return str(path.resolve())
        return explicit

    env_path = os.getenv("MH_MODEL_PATH")
    if env_path:
        return resolve_model_source(env_path)

    local = default_local_dir()
    if has_weights(local):
        return str(local.resolve())
    return os.getenv("HUGGING_FACE_MODEL_ID", DEFAULT_HUB_ID)


@lru_cache(maxsize=2)
def _load_cached(source: str):
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise ModelNotAvailableError(
            "Install the packages in requirements.txt before loading the model."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(source)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    raw_labels = getattr(model.config, "id2label", None) or ID2LABEL
    return {
        "model": model,
        "tokenizer": tokenizer,
        "device": device,
        "id2label": raw_labels,
        "source": source,
    }


def load_bundle(model_source: Optional[str] = None) -> dict:
    return _load_cached(resolve_model_source(model_source))


def predict(text: str, model_source: Optional[str] = None) -> dict:
    """Classify one string. Raises ValueError on blank input before any download."""
    if text is None or not str(text).strip():
        raise ValueError("Text is empty.")
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Text is empty after cleaning.")

    bundle = load_bundle(model_source)
    import torch

    encoded = bundle["tokenizer"](
        cleaned,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH,
    )
    device = bundle["device"]
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.no_grad():
        logits = bundle["model"](**encoded).logits[0].detach().float().cpu().tolist()
    result = prediction_from_logits(logits, bundle["id2label"])
    result["model"] = bundle["source"]
    result["cleaned_text"] = cleaned
    return result
