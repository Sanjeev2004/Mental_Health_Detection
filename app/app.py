"""Streamlit demo. The page renders before any model download."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from mental_health.inference import ModelNotAvailableError, predict

st.set_page_config(page_title="Mental Health Detector", page_icon="😌", layout="centered")

st.title("Mental Health Detector")
st.markdown(
    "Classifies a short English statement into **Normal**, **Stress/Anxiety**, or **Depressed** "
    "with a fine-tuned DistilBERT model."
)

with st.sidebar:
    st.header("About")
    st.markdown(
        """
This is a student portfolio demo.

The three labels come from social-media status tags, not from a clinical interview.
Statements tagged suicidal in the training data were merged into **Depressed**, so the
model has no separate crisis class.

If you need help now, contact local emergency services. In the United States, call or text **988**.
"""
    )

text = st.text_area(
    "Type a statement:",
    height=150,
    placeholder="Example: I have been sleeping badly and I cannot focus on work.",
)

analyze_button = st.button("Analyze", type="primary")

SUGGESTIONS = {
    "normal": "The model read this as closer to the normal class. This is not a health assessment.",
    "stress_anxiety": (
        "The model read this as closer to the stress/anxiety class. "
        "If the feeling is getting in the way of daily life, a counselor or a trusted person can help."
    ),
    "depressed": (
        "The model read this as closer to the depressed class. That class also absorbed "
        "statements tagged suicidal in the training set, and the model cannot tell those apart. "
        "If you might act on thoughts of suicide, contact local emergency services. "
        "In the United States, call or text 988."
    ),
}


if analyze_button:
    if not text.strip():
        st.warning("Enter some text to analyze.")
    else:
        try:
            with st.spinner("Running the classifier..."):
                result = predict(text)
        except ValueError as exc:
            st.warning(str(exc))
        except ModelNotAvailableError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"The model could not score this text: {exc}")
        else:
            st.subheader("Prediction")
            if result["label_id"] == "normal":
                st.success(result["label"])
            elif result["label_id"] == "stress_anxiety":
                st.warning(result["label"])
            else:
                st.error(result["label"])

            st.metric("Confidence", f"{result['confidence'] * 100:.1f}%")
            st.subheader("Class probabilities")
            for name, probability in result["probabilities"].items():
                st.progress(min(float(probability), 1.0), text=f"{name}: {probability * 100:.2f}%")
            st.subheader("How to read this")
            st.info(
                SUGGESTIONS.get(
                    result["label_id"],
                    "The checkpoint returned a label outside the three classes in the training notebook.",
                )
            )
            st.caption(f"Weights: `{result['model']}`. Cleaned text: `{result['cleaned_text']}`")
            st.caption(
                "Educational demo only. The score is not a diagnosis and should not be used "
                "for clinical, hiring, or crisis decisions."
            )
