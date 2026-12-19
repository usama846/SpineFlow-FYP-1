"""
SpineFlow - Page 3: Exercise plan
"""

import streamlit as st
from utils import EXERCISE_DB, inject_css

st.set_page_config(page_title="Exercise Plan", layout="centered")
inject_css()
st.title("Recommended exercises")

if "prediction" not in st.session_state:
    st.warning("No diagnosis found. Please upload an X-ray first.")
    if st.button("Go to upload page"):
        st.switch_page("Home.py")
    st.stop()

prediction = st.session_state["prediction"]
exercises = EXERCISE_DB.get(prediction, [])

st.write(f"Based on your result (**{prediction}**), here are matched exercises:")

for i, ex in enumerate(exercises):
    with st.container(border=True):
        st.subheader(ex["name"])
        st.write(ex["instructions"])
        if st.button(f"Record/upload this exercise", key=f"select_{i}"):
            st.session_state["selected_exercise"] = ex
            st.switch_page("pages/3_Upload_Video.py")

if not exercises:
    st.info("No exercises found for this class. Check EXERCISE_DB in utils.py.")
