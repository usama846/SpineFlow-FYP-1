"""
SpineFlow - Page 6: Session report
"""

import json
import streamlit as st
from utils import inject_css

st.set_page_config(page_title="Session Report", layout="centered")
inject_css()
st.title("Session report")

required_keys = ["prediction", "confidence", "selected_exercise", "pose_report"]
if not all(k in st.session_state for k in required_keys):
    st.warning("Session incomplete. Please complete all steps first.")
    if st.button("Start over"):
        st.switch_page("Home.py")
    st.stop()

summary = {
    "xray_diagnosis": st.session_state["prediction"],
    "diagnosis_confidence_pct": round(st.session_state["confidence"], 1),
    "exercise_performed": st.session_state["selected_exercise"]["name"],
    "good_form_percentage": st.session_state["pose_report"]["good_form_percentage"],
}

st.subheader("Summary")
st.write(f"**Diagnosis:** {summary['xray_diagnosis']} ({summary['diagnosis_confidence_pct']}% confidence)")
st.write(f"**Exercise performed:** {summary['exercise_performed']}")
st.write(f"**Form quality:** {summary['good_form_percentage']}% good form")

report_json = json.dumps(summary, indent=2)
st.download_button(
    "Download session report (JSON)",
    data=report_json,
    file_name="spineflow_session_report.json",
    mime="application/json",
)

if st.button("Start a new session"):
    for key in ["xray_image", "prediction", "confidence", "all_scores",
                "selected_exercise", "pose_report", "annotated_video_path"]:
        st.session_state.pop(key, None)
    st.switch_page("Home.py")
