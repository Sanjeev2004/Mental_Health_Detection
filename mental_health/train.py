"""Fine-tune distilbert-base-uncased the way notebook 03 did.

The notebook created a validation split and passed it to Trainer, but it did
not set an evaluation strategy, so validation was not used to pick checkpoints.
This script does the same unless you pass ``--eval-each-epoch``.

The notebook imported ``CrossEntropyLoss`` and never called it. Trainer's
default single-label loss is used here as well. Class weights are not applied.

Requires the extra packages in requirements-train.txt and the Kaggle CSV.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from mental_health.constants import MAX_LENGTH, MODEL_CHECKPOINT
from mental_health.data import load_raw_csv, prepare_frame, split_train_val_test
from mental_health.labels import ID2LABEL, LABEL2ID
from mental_health.preprocess import clean_text

# Notebook TrainingArguments, plus seed=42 which is the library default the
# notebook left unset. The split uses random_state=42 explicitly.
TRAIN_DEFAULTS = {
    "num_train_epochs": 3,
    "learning_rate": 2e-5,
    "weight_decay": 0.01,
    "per_device_train_batch_size": 16,
    "per_device_eval_batch_size": 32,
    "logging_steps": 100,
    "save_steps": 10_000_000,
    "save_total_limit": 1,
    "max_length": MAX_LENGTH,
    "model_checkpoint": MODEL_CHECKPOINT,
    "test_size": 0.3,
    "random_state": 42,
    "seed": 42,
}


def build_training_arguments(output_dir: str, eval_each_epoch: bool):
    import torch
    from transformers import TrainingArguments

    kwargs = dict(
        output_dir=output_dir,
        num_train_epochs=TRAIN_DEFAULTS["num_train_epochs"],
        learning_rate=TRAIN_DEFAULTS["learning_rate"],
        weight_decay=TRAIN_DEFAULTS["weight_decay"],
        per_device_train_batch_size=TRAIN_DEFAULTS["per_device_train_batch_size"],
        per_device_eval_batch_size=TRAIN_DEFAULTS["per_device_eval_batch_size"],
        fp16=torch.cuda.is_available(),
        logging_steps=TRAIN_DEFAULTS["logging_steps"],
        save_steps=TRAIN_DEFAULTS["save_steps"],
        save_total_limit=TRAIN_DEFAULTS["save_total_limit"],
        report_to="none",
        seed=TRAIN_DEFAULTS["seed"],
    )
    if eval_each_epoch:
        kwargs["eval_strategy"] = "epoch"
    try:
        return TrainingArguments(**kwargs)
    except TypeError:
        if "eval_strategy" in kwargs:
            kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
        return TrainingArguments(**kwargs)


def train(
    data_path: str,
    output_dir: str,
    text_col: str | None = None,
    label_col: str | None = None,
    eval_each_epoch: bool = False,
) -> None:
    import torch
    from datasets import Dataset, DatasetDict
    from transformers import (
        AutoConfig,
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
    )

    from mental_health.metrics import scores_from_predictions

    frame = prepare_frame(load_raw_csv(data_path), text_col=text_col, label_col=label_col)
    print("Rows after 3-class mapping:", len(frame))
    print(frame["mh_label_text"].value_counts().to_string())

    train_df, val_df, test_df = split_train_val_test(
        frame,
        test_size=TRAIN_DEFAULTS["test_size"],
        random_state=TRAIN_DEFAULTS["random_state"],
    )
    print(f"Split sizes: Train: {len(train_df)} Val: {len(val_df)} Test: {len(test_df)}")

    def to_dataset(split_frame):
        dataset = Dataset.from_pandas(split_frame[["statement", "label"]], preserve_index=False)
        return dataset

    dataset = DatasetDict(
        {
            "train": to_dataset(train_df),
            "validation": to_dataset(val_df),
            "test": to_dataset(test_df),
        }
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)

    def tokenize(batch):
        texts = [clean_text(text) for text in batch["statement"]]
        return tokenizer(texts, truncation=True, padding=False, max_length=MAX_LENGTH)

    tokenized = dataset.map(tokenize, batched=True)
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    config = AutoConfig.from_pretrained(
        MODEL_CHECKPOINT,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_CHECKPOINT, config=config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print("Device:", device)

    trainer = Trainer(
        model=model,
        args=build_training_arguments(output_dir, eval_each_epoch),
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt"),
    )
    print("Starting training...")
    trainer.train()
    print("Training finished.")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(destination))
    tokenizer.save_pretrained(str(destination))
    print(f"Model saved at {destination}")

    predicted = trainer.predict(tokenized["test"])
    pred_ids = predicted.predictions.argmax(axis=-1)
    summary = scores_from_predictions(predicted.label_ids, pred_ids)
    print("\n=== TEST METRICS (this run) ===")
    print("Accuracy:", summary["accuracy"])
    print("Macro F1:", summary["macro_f1"])
    print(summary["report_text"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune the 3-class DistilBERT classifier.")
    parser.add_argument("--data", required=True, help="Path to the mental-health CSV.")
    parser.add_argument(
        "--output-dir",
        default="models/base_model/mh_3class_distil_final",
        help="Where to write the fine-tuned model. Weight files are gitignored.",
    )
    parser.add_argument("--text-col", default=None)
    parser.add_argument("--label-col", default=None)
    parser.add_argument(
        "--eval-each-epoch",
        action="store_true",
        help="Compute validation metrics every epoch. The notebook did not.",
    )
    args = parser.parse_args(argv)
    train(
        data_path=args.data,
        output_dir=args.output_dir,
        text_col=args.text_col,
        label_col=args.label_col,
        eval_each_epoch=args.eval_each_epoch,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
