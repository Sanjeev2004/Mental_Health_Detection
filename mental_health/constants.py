"""Shared settings taken from notebook/03_model_training_BERT.ipynb."""

MAX_LENGTH = 128
MODEL_CHECKPOINT = "distilbert-base-uncased"
DEFAULT_HUB_ID = "recklessme/mh_3class_distil_final"
LOCAL_MODEL_PARTS = ("models", "base_model", "mh_3class_distil_final")

# Public dataset whose seven status labels match the values printed by the
# training notebook. The CSV used for that run is not committed.
DATASET_NAME = "Sentiment Analysis for Mental Health"
DATASET_URL = (
    "https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health"
)
GOEMOTIONS_URL = (
    "https://github.com/google-research/google-research/tree/master/goemotions"
)
