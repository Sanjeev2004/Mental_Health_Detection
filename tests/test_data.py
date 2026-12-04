import pandas as pd

from mental_health.data import prepare_frame, resolve_column, split_train_val_test
from mental_health.labels import RAW_TO_3CLASS, map_raw_label
from tests.notebook_support import code_cells


def test_label_map_matches_notebook():
    source = next(cell for cell in code_cells() if "label_to_3class" in cell)
    snippet = source[source.index("label_to_3class") :]
    namespace = {}
    exec(snippet, namespace)
    assert namespace["label_to_3class"] == RAW_TO_3CLASS


def test_known_labels_and_dropped_labels():
    assert map_raw_label("Depression") == "depressed"
    assert map_raw_label("Suicidal") == "depressed"
    assert map_raw_label("Anxiety") == "stress_anxiety"
    assert map_raw_label("Stress") == "stress_anxiety"
    assert map_raw_label("Normal") == "normal"
    assert map_raw_label("Bipolar") is None
    assert map_raw_label("Personality disorder") is None
    assert map_raw_label(None) is None
    assert map_raw_label(float("nan")) is None


def test_prepare_drops_unmapped_rows():
    frame = pd.DataFrame(
        {
            "Statement": ["a", "b", "c", "d", None, "e"],
            "status": ["Depression", "Bipolar", "Anxiety", "Personality disorder", "Normal", "Normal"],
        }
    )
    prepared = prepare_frame(frame)
    assert list(prepared["mh_label_text"]) == ["depressed", "stress_anxiety", "normal"]
    assert list(prepared["label"]) == [2, 1, 0]
    assert list(prepared["statement"]) == ["a", "c", "e"]


def test_resolve_column_reports_unknown_name():
    frame = pd.DataFrame({"statement": ["a"], "status": ["Normal"]})
    try:
        resolve_column(frame, "missing", ("statement",), "text")
    except ValueError as exc:
        assert "missing" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_split_is_deterministic_and_covers_every_class():
    rows = []
    for label, count in ((0, 50), (1, 30), (2, 20)):
        for index in range(count):
            rows.append({"statement": f"{label}-{index}", "label": label, "mh_label_text": "x"})
    frame = pd.DataFrame(rows)
    first = split_train_val_test(frame)
    second = split_train_val_test(frame)
    for left, right in zip(first, second):
        pd.testing.assert_frame_equal(left.reset_index(drop=True), right.reset_index(drop=True))
    assert sum(len(part) for part in first) == len(frame)
    for part in first:
        assert set(part["label"]) == {0, 1, 2}
    # 30% holdout, then half of that holdout, same recipe as the notebook.
    assert len(first[0]) == 70
    assert len(first[1]) + len(first[2]) == 30
