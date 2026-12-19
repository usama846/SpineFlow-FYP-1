"""
SpineFlow - Page 2: Diagnosis result
"""

import streamlit as st
from utils import inject_css

st.set_page_config(page_title="Diagnosis Result", layout="centered")
inject_css()
st.title("Diagnosis result")

if "prediction" not in st.session_state:
    st.warning("No X-ray analyzed yet. Please upload one first.")
    if st.button("Go to upload page"):
        st.switch_page("Home.py")
    st.stop()

st.image(st.session_state["xray_image"], caption="Analyzed X-ray", use_container_width=True)

prediction = st.session_state["prediction"]
confidence = st.session_state["confidence"]
all_scores = st.session_state["all_scores"]

st.subheader(f"Predicted class: {prediction}")
st.metric("Confidence", f"{confidence:.1f}%")

st.write("Full class probabilities:")
st.bar_chart(all_scores)

st.warning(
    "This is a preliminary AI classification generated for academic purposes only. "
    "It is not a substitute for professional medical interpretation."
)

if st.button("View recommended exercises", type="primary"):
    st.switch_page("pages/2_Exercise_Plan.py")
