"""Score a CSV with the saved classifier and print accuracy and macro F1.

Default split is the same held-out test portion the notebook evaluated.
This does not print the Colab numbers as if they were produced here.
"""

from __future__ import annotations

import argparse

from mental_health.constants import MAX_LENGTH
from mental_health.data import load_raw_csv, prepare_frame, split_train_val_test
from mental_health.inference import load_bundle
from mental_health.metrics import scores_from_predictions
from mental_health.preprocess import clean_text
from mental_health.recorded import RECORDED_TEST_ACCURACY, RECORDED_TEST_MACRO_F1
from mental_health.train import TRAIN_DEFAULTS


def predict_ids(texts: list[str], bundle: dict, batch_size: int) -> list[int]:
    import torch

    model = bundle["model"]
    tokenizer = bundle["tokenizer"]
    device = bundle["device"]
    predicted: list[int] = []
    for start in range(0, len(texts), batch_size):
        chunk = [clean_text(text) for text in texts[start : start + batch_size]]
        encoded = tokenizer(
            chunk,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=MAX_LENGTH,
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            logits = model(**encoded).logits
        predicted.extend(logits.argmax(dim=-1).cpu().tolist())
    return predicted


def evaluate(
    data_path: str,
    model_source: str | None,
    split: str,
    text_col: str | None,
    label_col: str | None,
    batch_size: int,
) -> dict:
    frame = prepare_frame(load_raw_csv(data_path), text_col=text_col, label_col=label_col)
    train_df, val_df, test_df = split_train_val_test(
        frame,
        test_size=TRAIN_DEFAULTS["test_size"],
        random_state=TRAIN_DEFAULTS["random_state"],
    )
    chosen = {"train": train_df, "validation": val_df, "test": test_df}[split]
    bundle = load_bundle(model_source)
    pred_ids = predict_ids(chosen["statement"].astype(str).tolist(), bundle, batch_size)
    summary = scores_from_predictions(chosen["label"].tolist(), pred_ids)
    summary["rows"] = len(chosen)
    summary["split"] = split
    summary["model"] = bundle["source"]
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the 3-class classifier on a CSV.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", default=None, help="Local weights directory or Hugging Face id.")
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--text-col", default=None)
    parser.add_argument("--label-col", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args(argv)

    summary = evaluate(
        data_path=args.data,
        model_source=args.model,
        split=args.split,
        text_col=args.text_col,
        label_col=args.label_col,
        batch_size=args.batch_size,
    )
    print(f"Model: {summary['model']}")
    print(f"Split: {summary['split']}  rows: {summary['rows']}")
    print("Accuracy:", summary["accuracy"])
    print("Macro F1:", summary["macro_f1"])
    print(summary["report_text"])
    print(
        "Notebook 03 printed test accuracy "
        f"{RECORDED_TEST_ACCURACY} and macro F1 {RECORDED_TEST_MACRO_F1} "
        "for its Colab run. The scores above are from this process only."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
