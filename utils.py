"""
SpineFlow - Shared utilities (FINAL - gatekeeper v4)
----------------------------------------------------------------
Loads both models: the gatekeeper (Spine vs Other) and the main
3-class diagnostic CNN. The gatekeeper runs FIRST - if an uploaded
image isn't recognized as a spine X-ray, the diagnostic model never
even runs, and the app shows a clear rejection message instead.
"""

import os
import torch
import streamlit as st
from PIL import Image
from torchvision import transforms

from train_spine_cnn import build_model
from train_gatekeeper import build_gatekeeper_model

MODEL_PATH = os.path.join(os.path.dirname(__file__), "spine_model_v5.pth")
GATEKEEPER_PATH = os.path.join(os.path.dirname(__file__), "gatekeeper_model_v4.pth")

# How confident the gatekeeper must be that an image IS a spine X-ray
# before we let it through to diagnosis. Lowered from 0.70 to 0.60
# after testing showed some legitimate spine X-rays (harder cases,
# unusual framing) scoring in the 60-70% range - 0.60 gives real
# spine X-rays more margin while staying well above where genuine
# non-spine images typically land (dental/chest/hand tests scored
# under 10% in our validation).
GATEKEEPER_THRESHOLD = 0.60

INFERENCE_TRANSFORM = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


@st.cache_resource
def load_model():
    checkpoint = torch.load(MODEL_PATH, map_location="cpu")
    classes = checkpoint["classes"]
    model = build_model(num_classes=len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, classes


@st.cache_resource
def load_gatekeeper():
    checkpoint = torch.load(GATEKEEPER_PATH, map_location="cpu")
    classes = checkpoint["classes"]  # expected: ['Other', 'Spine']
    model = build_gatekeeper_model()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, classes


def check_is_spine_xray(image: Image.Image):
    """
    Runs the gatekeeper model. Returns (is_spine: bool, spine_confidence: float)
    """
    model, classes = load_gatekeeper()
    tensor = INFERENCE_TRANSFORM(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)[0]

    spine_idx = classes.index("Spine")
    spine_confidence = probs[spine_idx].item()
    is_spine = spine_confidence >= GATEKEEPER_THRESHOLD

    return is_spine, spine_confidence * 100


def predict_xray(image: Image.Image):
    """
    Takes a PIL image, returns (predicted_class, confidence_pct, all_scores_dict)
    Only call this AFTER check_is_spine_xray() has confirmed it's a spine X-ray.
    """
    model, classes = load_model()
    tensor = INFERENCE_TRANSFORM(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)[0]

    predicted_idx = probs.argmax().item()
    predicted_class = classes[predicted_idx]
    confidence = probs[predicted_idx].item() * 100
    all_scores = {classes[i]: round(probs[i].item() * 100, 1) for i in range(len(classes))}

    return predicted_class, confidence, all_scores


def inject_css():
    st.markdown(
        """
        <style>
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #131c31;
            border: 1px solid #24304d;
            border-radius: 12px;
            padding: 8px;
        }
        div[data-testid="stFileUploaderDropzone"] {
            background-color: #131c31;
            border: 2px dashed #2c3e63;
            border-radius: 12px;
        }
        button[kind="primary"] {
            background-color: #38bdf8;
            color: #04121f;
            border-radius: 8px;
            border: none;
        }
        button[kind="primary"]:hover {
            background-color: #0ea5e9;
            color: #04121f;
        }
        div[data-testid="stMetric"] {
            background-color: #131c31;
            border: 1px solid #24304d;
            border-radius: 10px;
            padding: 10px;
        }
        h1, h2, h3 {
            color: #e2e8f0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


EXERCISE_DB = {
    "Normal": [
        {"name": "General core stability",
         "instructions": "Lie on your back, knees bent. Engage your core and hold for 10 seconds, repeat 10 times.",
         "exercise_key": "hip_flexion"},
        {"name": "Posture maintenance stretch",
         "instructions": "Stand tall, shoulder blades pulled back gently, hold 15 seconds, repeat 5 times.",
         "exercise_key": "cervical_tilt"},
    ],
    "Scol": [
        {"name": "Side plank (affected side)",
         "instructions": "Hold a side plank on the weaker side for 15-20 seconds, 3 sets, to build asymmetric core strength.",
         "exercise_key": "hip_flexion"},
        {"name": "Cat-cow stretch",
         "instructions": "On hands and knees, alternate arching and rounding your back slowly, 10 repetitions.",
         "exercise_key": "hip_flexion"},
        {"name": "Standing lateral stretch",
         "instructions": "Reach one arm overhead and lean gently to the opposite side, hold 15 seconds each side.",
         "exercise_key": "cervical_tilt"},
    ],
    "Spond": [
        {"name": "Pelvic tilt",
         "instructions": "Lie on your back, knees bent, flatten your lower back into the floor by tightening your abdomen. Hold 5 seconds, repeat 10 times.",
         "exercise_key": "hip_flexion"},
        {"name": "Partial squat (controlled depth)",
         "instructions": "Perform a shallow, controlled squat, keeping knees aligned with toes. 3 sets of 10.",
         "exercise_key": "squat"},
        {"name": "Bridge exercise",
         "instructions": "Lie on your back, knees bent, lift hips until body forms a straight line shoulders-to-knees. Hold 5 seconds, repeat 10 times.",
         "exercise_key": "hip_flexion"},
    ],
}
