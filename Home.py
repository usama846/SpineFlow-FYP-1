"""
SpineFlow - Page 1: Landing / Upload X-ray (UPDATED with gatekeeper check)
"""

import streamlit as st
from PIL import Image
from utils import predict_xray, inject_css, check_is_spine_xray

st.set_page_config(page_title="SpineFlow", page_icon=None, layout="centered")
inject_css()

st.title("SpineFlow")
st.write(
    "Upload a spinal X-ray to get a preliminary AI classification and a "
    "matched rehabilitation exercise plan."
)

uploaded_file = st.file_uploader("Upload spinal X-ray", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded X-ray", use_container_width=True)

    if st.button("Analyze X-ray", type="primary"):
        with st.spinner("Checking image..."):
            is_spine, spine_confidence = check_is_spine_xray(image)

        if not is_spine:
            st.error(
                f"This doesn't appear to be a spinal X-ray "
                f"(spine confidence: {spine_confidence:.1f}%). "
                f"SpineFlow only analyzes lumbar/cervical spine radiographs. "
                f"Please upload a spinal X-ray to continue."
            )
        else:
            with st.spinner("Running classification..."):
                predicted_class, confidence, all_scores = predict_xray(image)

            st.session_state["xray_image"] = image
            st.session_state["prediction"] = predicted_class
            st.session_state["confidence"] = confidence
            st.session_state["all_scores"] = all_scores

            st.switch_page("pages/1_Diagnosis_Result.py")
else:
    st.info("Upload an X-ray image to begin.")
