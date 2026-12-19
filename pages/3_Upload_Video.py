"""
SpineFlow - Page 4: Upload exercise video
"""

import os
import tempfile

import streamlit as st
from pose_angle_tracker import analyze_video, EXERCISE_TARGETS
from utils import inject_css

st.set_page_config(page_title="Upload Exercise Video", layout="centered")
inject_css()
st.title("Upload your exercise video")

if "selected_exercise" not in st.session_state:
    st.warning("No exercise selected. Please pick one first.")
    if st.button("Go to exercise plan"):
        st.switch_page("pages/2_Exercise_Plan.py")
    st.stop()

selected_exercise = st.session_state["selected_exercise"]
st.write(f"Selected exercise: **{selected_exercise['name']}**")
st.caption(selected_exercise["instructions"])

exercise_key = selected_exercise.get("exercise_key", "squat")
if exercise_key not in EXERCISE_TARGETS:
    st.error(f"'{exercise_key}' is not defined in pose_angle_tracker.py EXERCISE_TARGETS.")
    st.stop()

video_file = st.file_uploader("Upload video (mp4, mov)", type=["mp4", "mov"])

if video_file is not None:
    st.video(video_file)

    if st.button("Analyze form", type="primary"):
        with st.spinner("Analyzing posture, this may take a minute..."):
            # Save uploaded video to a temp file so OpenCV can read it
            tmp_dir = tempfile.mkdtemp()
            input_path = os.path.join(tmp_dir, "input_video.mp4")
            with open(input_path, "wb") as f:
                f.write(video_file.read())

            output_video_path = os.path.join(tmp_dir, "annotated_output.mp4")
            output_report_path = os.path.join(tmp_dir, "session_report.json")

            report = analyze_video(
                video_path=input_path,
                exercise=exercise_key,
                output_video=output_video_path,
                output_report=output_report_path,
            )

        st.session_state["pose_report"] = report
        st.session_state["annotated_video_path"] = output_video_path
        st.switch_page("pages/4_Posture_Feedback.py")
else:
    st.info("Upload a video of the exercise to get form feedback.")
