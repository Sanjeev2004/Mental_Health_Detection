from mental_health.recorded import (
    RECORDED_CLASS_COUNTS,
    RECORDED_EXAMPLE_LABEL,
    RECORDED_EXAMPLE_SCORES,
    RECORDED_SPLIT,
    RECORDED_TEST_ACCURACY,
    RECORDED_TEST_MACRO_F1,
    RECORDED_TEST_SUPPORT,
)
from tests.notebook_support import output_text


def test_recorded_figures_match_notebook_output():
    printed = output_text()
    assert f"Accuracy: {RECORDED_TEST_ACCURACY}" in printed
    assert f"Macro F1: {RECORDED_TEST_MACRO_F1}" in printed
    assert "Train: 34178 Val: 7324 Test: 7325" in printed
    assert RECORDED_EXAMPLE_LABEL == "depressed"
    for name, score in RECORDED_EXAMPLE_SCORES.items():
        assert str(score) in printed
        assert name in printed
    for name, count in RECORDED_CLASS_COUNTS.items():
        assert str(count) in printed
    for count in RECORDED_TEST_SUPPORT.values():
        assert str(count) in printed


def test_recorded_counts_add_up():
    assert sum(RECORDED_CLASS_COUNTS.values()) == sum(RECORDED_SPLIT.values()) == 48827
    assert sum(RECORDED_TEST_SUPPORT.values()) == RECORDED_SPLIT["test"] == 7325
    assert abs(sum(RECORDED_EXAMPLE_SCORES.values()) - 1) < 1e-6
