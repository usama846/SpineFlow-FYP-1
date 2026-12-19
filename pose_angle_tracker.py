"""
SpineFlow - Pose Angle Tracker (SO3)
-------------------------------------
Analyzes an UPLOADED patient exercise video (no webcam, no sensors —
matches your proposal's "software-only, no wearables" constraint) using
MediaPipe Pose. It extracts joint landmarks frame-by-frame, computes
anatomically relevant angles, and gives correctness feedback against a
target range with a per-exercise tolerance (see EXERCISE_TARGETS).

HOW TO USE
1. Install requirements:
   pip install mediapipe opencv-python numpy

2. Run on a video file:
   python pose_angle_tracker.py --video patient_squat.mp4 --exercise squat

3. Outputs:
   - annotated_output.mp4  (video with skeleton + angle overlay + feedback text)
   - session_report.json   (per-frame angles + summary: % frames in good form)

You can plug this straight into the Streamlit app: the CLI logic below
lives in analyze_video(), which you can import and call from app.py.
"""

import argparse
import json
import math

import cv2
import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils


# ---------------------------------------------------------------------------
# Exercise definitions: which 3 joints define the angle, and the "good form"
# target range. Extend this dict as you add more of your 15-20 exercises.
# ---------------------------------------------------------------------------
EXERCISE_TARGETS = {
    "squat": {
        "joint_triplet": ("LEFT_HIP", "LEFT_KNEE", "LEFT_ANKLE"),
        "target_angle": 90,   # knee flexion at bottom of squat
        "tolerance": 25,      # widened from 10 after testing: a natural squat only briefly passes through a +-10 band
        "description": "Hip-Knee-Ankle angle at squat depth",
    },
    "hip_flexion": {
        "joint_triplet": ("LEFT_SHOULDER", "LEFT_HIP", "LEFT_KNEE"),
        "target_angle": 45,
        "tolerance": 10,
        "description": "Shoulder-Hip-Knee flexion angle",
    },
    "cervical_tilt": {
        "joint_triplet": ("LEFT_SHOULDER", "NOSE", "RIGHT_SHOULDER"),
        "target_angle": 90,
        "tolerance": 10,
        "description": "Neck tilt symmetry check",
    },
}


def calculate_angle(a, b, c):
    """Angle at point b, formed by points a-b-c. Points are (x, y)."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
    angle = np.degrees(np.arccos(cosine_angle))
    return angle


def get_landmark_xy(landmarks, name, w, h):
    lm = landmarks[mp_pose.PoseLandmark[name].value]
    return (lm.x * w, lm.y * h)


def analyze_video(video_path, exercise="squat", output_video="annotated_output.mp4",
                   output_report="session_report.json"):
    if exercise not in EXERCISE_TARGETS:
        raise ValueError(f"Unknown exercise '{exercise}'. "
                          f"Choose from {list(EXERCISE_TARGETS.keys())}")

    target = EXERCISE_TARGETS[exercise]
    p1_name, p2_name, p3_name = target["joint_triplet"]
    target_angle = target["target_angle"]
    tolerance = target["tolerance"]

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_video, fourcc, fps, (w, h))

    frame_results = []
    good_form_count = 0
    total_frames = 0

    with mp_pose.Pose(min_detection_confidence=0.5,
                       min_tracking_confidence=0.5) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(image_rgb)

            feedback = "No person detected"
            angle = None

            if results.pose_landmarks:
                landmarks = results.pose_landmarks.landmark
                try:
                    p1 = get_landmark_xy(landmarks, p1_name, w, h)
                    p2 = get_landmark_xy(landmarks, p2_name, w, h)
                    p3 = get_landmark_xy(landmarks, p3_name, w, h)
                    angle = calculate_angle(p1, p2, p3)

                    diff = abs(angle - target_angle)
                    if diff <= tolerance:
                        feedback = "Good form"
                        good_form_count += 1
                        color = (0, 200, 0)
                    else:
                        direction = "too deep" if angle < target_angle else "not deep enough"
                        feedback = f"Adjust: {direction} ({angle:.1f} deg vs target {target_angle} deg)"
                        color = (0, 0, 255)

                    mp_drawing.draw_landmarks(
                        frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                    cv2.putText(frame, feedback, (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                    cv2.putText(frame, f"Angle: {angle:.1f} deg", (20, 75),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                except (KeyError, IndexError):
                    pass

            total_frames += 1
            frame_results.append({
                "frame": total_frames,
                "angle": round(angle, 2) if angle is not None else None,
                "feedback": feedback,
            })

            out.write(frame)

    cap.release()
    out.release()

    good_form_pct = (good_form_count / total_frames * 100) if total_frames else 0

    report = {
        "exercise": exercise,
        "description": target["description"],
        "target_angle": target_angle,
        "tolerance": tolerance,
        "total_frames_analyzed": total_frames,
        "good_form_percentage": round(good_form_pct, 1),
        "frame_by_frame": frame_results,
    }

    with open(output_report, "w") as f:
        json.dump(report, f, indent=2)

    print(f"Analyzed {total_frames} frames.")
    print(f"Good form: {good_form_pct:.1f}% of frames.")
    print(f"Annotated video saved to: {output_video}")
    print(f"Full report saved to: {output_report}")

    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, required=True, help="Path to patient video file")
    parser.add_argument("--exercise", type=str, default="squat",
                         choices=list(EXERCISE_TARGETS.keys()))
    parser.add_argument("--output_video", type=str, default="annotated_output.mp4")
    parser.add_argument("--output_report", type=str, default="session_report.json")
    args = parser.parse_args()

    analyze_video(args.video, args.exercise, args.output_video, args.output_report)


if __name__ == "__main__":
    main()
