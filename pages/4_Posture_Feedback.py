"""
SpineFlow - Page 5: Posture feedback
"""

import streamlit as st
from utils import inject_css

st.set_page_config(page_title="Posture Feedback", layout="centered")
inject_css()
st.title("Posture feedback")

if "pose_report" not in st.session_state:
    st.warning("No video analyzed yet.")
    if st.button("Go to video upload"):
        st.switch_page("pages/3_Upload_Video.py")
    st.stop()

report = st.session_state["pose_report"]

st.video(st.session_state["annotated_video_path"])

st.subheader(f"Exercise: {report['exercise']}")
st.caption(report["description"])

good_pct = report["good_form_percentage"]
st.metric("Good form", f"{good_pct}%")

if good_pct >= 80:
    st.success("Great form overall.")
elif good_pct >= 50:
    st.warning("Form is inconsistent - review the flagged frames below.")
else:
    st.error("Form needs significant correction. Consider reviewing with a physiotherapist.")

with st.expander("Frame-by-frame detail"):
    st.dataframe(report["frame_by_frame"])

if st.button("Finish session and view report", type="primary"):
    st.switch_page("pages/5_Session_Report.py")
