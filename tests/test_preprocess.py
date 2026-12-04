import re

from mental_health.preprocess import clean_text
from tests.notebook_support import code_cells, extract_function


def notebook_clean():
    source = next(cell for cell in code_cells() if "def clean_text" in cell)
    namespace = {"re": re}
    exec(extract_function(source, "clean_text"), namespace)
    return namespace["clean_text"]


SAMPLES = [
    "See http://a.com/x now @bob #wow   please!",
    "I'm OK — really, 100%.",
    "  lots   of    space  ",
    "www.example.com stays because the notebook only strips http",
    "https://example.com/a?q=1 tail",
    "",
]


def test_cleaner_matches_training_notebook():
    reference = notebook_clean()
    for sample in SAMPLES:
        assert clean_text(sample) == reference(sample)


def test_cleaner_keeps_case_and_punctuation():
    assert clean_text("See http://a.com/x now @bob #wow   please!") == "See now please!"
    assert clean_text("I'm OK — really, 100%.") == "I'm OK — really, 100%."
    # The notebook pattern is case-sensitive, so HTTP is left in place.
    assert clean_text("Hi HTTP://EXAMPLE.com") == "Hi HTTP://EXAMPLE.com"
