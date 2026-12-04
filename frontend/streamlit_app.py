"""Streamlit client for the FastAPI service in app/api.py."""

import os

import streamlit as st
import requests

st.set_page_config(page_title="Mental Health Detection System", page_icon=":brain:", layout="centered")

BACKEND_URL = os.getenv("MH_API_URL", "http://localhost:8000").rstrip("/")

st.title("Mental Health Detection System")
st.warning(
    "Academic demo. The API classifies text; it does not diagnose. "
    "If you need help now, contact local emergency services. In the United States, call or text 988."
)

text_input = st.text_area("Text for the API", height=150, placeholder="Enter a statement...")
analyze_button = st.button("Analyze", type="primary")

if analyze_button:
    if not text_input or not text_input.strip():
        st.warning("Enter some text to analyze.")
    else:
        with st.spinner("Calling the API..."):
            try:
                response = requests.post(
                    f"{BACKEND_URL}/predict",
                    json={"text": text_input.strip()},
                    timeout=60,
                )
            except requests.exceptions.ConnectionError:
                st.error(
                    f"Could not reach {BACKEND_URL}. Start it with: "
                    "`uvicorn app.api:app --host 0.0.0.0 --port 8000`"
                )
            except requests.exceptions.Timeout:
                st.error("The API did not respond in time.")
            except requests.exceptions.RequestException as exc:
                st.error(f"Request failed: {exc}")
            else:
                if response.status_code != 200:
                    st.error(f"API returned {response.status_code}: {response.text}")
                else:
                    result = response.json()
                    st.subheader("Prediction")
                    st.write(f"{result['label']} ({result['confidence'] * 100:.1f}%)")
                    st.bar_chart(result["probabilities"])
                    st.dataframe(
                        {
                            "Category": list(result["probabilities"].keys()),
                            "Probability": [f"{value:.4f}" for value in result["probabilities"].values()],
                        },
                        hide_index=True,
                        use_container_width=True,
                    )
