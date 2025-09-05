import streamlit as st
import cv2
import numpy as np
from main import run_proctoring

st.set_page_config(page_title="AI Proctoring", layout="wide")
st.title("AI Proctoring System")

frame_placeholder = st.empty()
status_placeholder = st.empty()  # NEW: show termination message

if 'running' not in st.session_state:
    st.session_state.running = False
if 'termination_reason' not in st.session_state:
    st.session_state.termination_reason = ""

if st.button("Start Exam"):
    st.session_state.running = True
    st.session_state.termination_reason = ""

if st.button("Stop Exam"):
    st.session_state.running = False

def display_frame(frame, termination_msg=None):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # If exam terminated, overlay the reason
    if termination_msg:
        cv2.putText(frame_rgb, termination_msg, (30, 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 3)
        status_placeholder.text(f"Exam Terminated: {termination_msg}")
    frame_placeholder.image(frame_rgb, channels="RGB")

# Wrapper to capture termination reason
def frame_callback(frame, termination_msg=None):
    display_frame(frame, termination_msg)

if st.session_state.running:
    try:
        run_proctoring(frame_callback=frame_callback)
    except SystemExit:
        # Catch the sys.exit() calls in main.py
        if not st.session_state.termination_reason:
            st.session_state.termination_reason = "Violation detected"
