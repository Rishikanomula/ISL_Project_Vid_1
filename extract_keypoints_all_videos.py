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
# Process Single Video
# -------------------------
def process_video(video_path):
    cap = cv2.VideoCapture(video_path)
    sequence = []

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
            sequence.append(keypoints)

    cap.release()
    return np.array(sequence)

# -------------------------
# Dataset Processing
# -------------------------
def process_dataset(dataset_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    for label in os.listdir(dataset_dir):
        label_path = os.path.join(dataset_dir, label)

        if not os.path.isdir(label_path):
            continue

        print(f"\nProcessing sentence: {label}")
        save_label_dir = os.path.join(output_dir, label)
        os.makedirs(save_label_dir, exist_ok=True)

        for video_file in os.listdir(label_path):
            if not video_file.lower().endswith(('.mp4', '.avi', '.mov')):
                continue

            video_path = os.path.join(label_path, video_file)
            save_path = os.path.join(
                save_label_dir,
                video_file.replace(".mp4", ".npy")
            )

            if os.path.exists(save_path):
                print(f"Skipping (already exists): {video_file}")
                continue

            keypoints = process_video(video_path)
            np.save(save_path, keypoints)

            print(f"Saved {video_file} | Shape: {keypoints.shape}")

# -------------------------
# Run
# -------------------------
if __name__ == "__main__":
    DATASET_DIR = "C:\\Rishika\\ISL_Project\\ISL_CSLRT_Corpus\\Videos_Sentence_Level"         # change if needed
    OUTPUT_DIR = "keypoints_dataset"

    process_dataset(DATASET_DIR, OUTPUT_DIR)
