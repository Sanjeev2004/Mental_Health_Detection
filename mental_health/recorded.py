"""Figures printed by notebook/03_model_training_BERT.ipynb.

They come from one Colab training run. This module does not recompute them,
and nothing in the repository checks that a new run matches them.
"""

RECORDED_TEST_ACCURACY = 0.9490784982935153
RECORDED_TEST_MACRO_F1 = 0.9288362609973534

# classification_report support column from the test-set cell.
RECORDED_TEST_SUPPORT = {
    "normal": 2452,
    "stress_anxiety": 964,
    "depressed": 3909,
}

# value_counts after the 3-class map, before the split.
RECORDED_CLASS_COUNTS = {
    "depressed": 26056,
    "normal": 16343,
    "stress_anxiety": 6428,
}

RECORDED_SPLIT = {"train": 34178, "validation": 7324, "test": 7325}

RECORDED_EXAMPLE_TEXT = "I feel completely hopeless and nothing will ever get better."
RECORDED_EXAMPLE_LABEL = "depressed"
RECORDED_EXAMPLE_SCORES = {
    "normal": 0.00016562170640099794,
    "stress_anxiety": 0.0005602910532616079,
    "depressed": 0.9992741942405701,
}
