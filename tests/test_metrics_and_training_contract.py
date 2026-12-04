from mental_health.labels import ID2LABEL
from mental_health.metrics import scores_from_predictions
from mental_health.scoring import prediction_from_logits, softmax
from mental_health.train import TRAIN_DEFAULTS
from tests.notebook_support import code_cells


def test_scores_match_a_hand_checked_case():
    y_true = [0, 0, 1, 2]
    y_pred = [0, 1, 1, 2]
    summary = scores_from_predictions(y_true, y_pred)
    assert summary["accuracy"] == 0.75
    # Per-class F1 is 2/3, 2/3, 1. Macro average is 7/9.
    assert abs(summary["macro_f1"] - (7 / 9)) < 1e-12
    assert "normal" in summary["report_text"]
    assert "stress_anxiety" in summary["report_text"]
    assert "depressed" in summary["report_text"]


def test_prediction_uses_id2label_order():
    result = prediction_from_logits([0.0, 0.0, 5.0], ID2LABEL)
    assert result["label_id"] == "depressed"
    assert result["label"] == "Depressed"
    assert result["confidence"] > 0.9
    assert list(result["probabilities"]) == ["Normal", "Stress/Anxiety", "Depressed"]
    assert abs(sum(result["probabilities"].values()) - 1) < 1e-9


def test_softmax_is_stable_for_large_logits():
    probs = softmax([1000.0, 1000.0])
    assert abs(probs[0] - 0.5) < 1e-9


def test_train_defaults_are_the_notebook_settings():
    source = "\n".join(code_cells())
    assert 'model_ckpt = "distilbert-base-uncased"' in source
    assert "num_train_epochs=3" in source
    assert "learning_rate=2e-5" in source
    assert "weight_decay=0.01" in source
    assert "per_device_train_batch_size=16" in source
    assert "per_device_eval_batch_size=32" in source
    assert "max_length=128" in source
    assert "random_state=42" in source
    assert "test_size=0.3" in source
    assert "fp16=torch.cuda.is_available()" in source
    assert TRAIN_DEFAULTS["num_train_epochs"] == 3
    assert TRAIN_DEFAULTS["learning_rate"] == 2e-5
    assert TRAIN_DEFAULTS["weight_decay"] == 0.01
    assert TRAIN_DEFAULTS["per_device_train_batch_size"] == 16
    assert TRAIN_DEFAULTS["per_device_eval_batch_size"] == 32
    assert TRAIN_DEFAULTS["max_length"] == 128
    assert TRAIN_DEFAULTS["model_checkpoint"] == "distilbert-base-uncased"
    assert TRAIN_DEFAULTS["random_state"] == 42
    assert TRAIN_DEFAULTS["test_size"] == 0.3
