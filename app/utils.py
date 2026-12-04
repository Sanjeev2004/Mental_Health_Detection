"""Shared helpers. New code should import the mental_health package directly."""

from mental_health.data import load_raw_csv as load_data
from mental_health.data import prepare_frame, split_train_val_test
from mental_health.labels import DISPLAY_NAMES as LABEL_MAPPING
from mental_health.preprocess import clean_text


def predict(text, model_source=None):
    from mental_health.inference import predict as predict_text

    return predict_text(text, model_source=model_source)


def split_data(frame, test_size=0.2, random_state=42):
    """Kept so older imports do not crash. The training split is stratified.

    ``test_size`` here is the fraction held out before that holdout is divided
    equally into validation and test. Prefer ``split_train_val_test``.
    """
    return split_train_val_test(frame, test_size=test_size, random_state=random_state)
