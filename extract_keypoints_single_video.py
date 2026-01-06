import cv2
import numpy as np
import mediapipe as mp
import os

# -------------------------
# MediaPipe Setup
# -------------------------
mp_holistic = mp.solutions.holistic

# -------------------------
# Keypoint Extraction
# -------------------------
def extract_keypoints(results):
    pose = np.zeros(33 * 4)
    lh = np.zeros(21 * 3)
    rh = np.zeros(21 * 3)

    if results.pose_landmarks:
        pose = np.array([[lm.x, lm.y, lm.z, lm.visibility]
                          for lm in results.pose_landmarks.landmark]).flatten()

    if results.left_hand_landmarks:
        lh = np.array([[lm.x, lm.y, lm.z]
                       for lm in results.left_hand_landmarks.landmark]).flatten()

    if results.right_hand_landmarks:
        rh = np.array([[lm.x, lm.y, lm.z]
                       for lm in results.right_hand_landmarks.landmark]).flatten()

    return np.concatenate([pose, lh, rh])

# -------------------------
# Video Processing
# -------------------------
def process_video(video_path, save_path):
    cap = cv2.VideoCapture(video_path)
    keypoints_sequence = []

    with mp_holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as holistic:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False

            results = holistic.process(image)

            keypoints = extract_keypoints(results)
            keypoints_sequence.append(keypoints)

    cap.release()
    keypoints_sequence = np.array(keypoints_sequence)

    np.save(save_path, keypoints_sequence)
    print(f"Saved keypoints: {save_path}")
    print(f"Shape: {keypoints_sequence.shape}")

# -------------------------
# Run
# -------------------------
if __name__ == "__main__":
    video_path = "C:\\Rishika\\ISL_Project\\ISL_CSLRT_Corpus\\Videos_Sentence_Level\\are you free today\\are you free today.mp4"   # change this
    save_dir = "keypoints"
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, "sample_video.npy")
    process_video(video_path, save_path)
