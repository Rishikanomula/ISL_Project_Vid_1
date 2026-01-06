import cv2
import mediapipe as mp

# =========================
# MediaPipe setup
# =========================
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# =========================
# Input video path
# =========================
VIDEO_PATH = r"C:\Rishika\ISL_Project\data\ISL_CSLRT_Corpus\Videos_Sentence_Level\why are you angry\angry (2).MP4"

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("❌ Error opening video file")
    exit()

# =========================
# Video writer setup (MUST be before loop)
# =========================
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(
    "keypoints_overlay.mp4",
    fourcc,
    fps,
    (width, height)
)

# =========================
# Holistic model
# =========================
with mp_holistic.Holistic(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    enable_segmentation=False,
    refine_face_landmarks=False
) as holistic:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Convert BGR → RGB
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False

        # Process frame
        results = holistic.process(image_rgb)

        image_rgb.flags.writeable = True
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        # =========================
        # Draw landmarks
        # =========================
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                image_bgr,
                results.pose_landmarks,
                mp_holistic.POSE_CONNECTIONS
            )

        if results.left_hand_landmarks:
            mp_drawing.draw_landmarks(
                image_bgr,
                results.left_hand_landmarks,
                mp_holistic.HAND_CONNECTIONS
            )

        if results.right_hand_landmarks:
            mp_drawing.draw_landmarks(
                image_bgr,
                results.right_hand_landmarks,
                mp_holistic.HAND_CONNECTIONS
            )

        if results.face_landmarks:
            mp_drawing.draw_landmarks(
                image_bgr,
                results.face_landmarks,
                mp_holistic.FACEMESH_TESSELATION
            )

        # =========================
        # SAVE FRAME (INSIDE LOOP)
        # =========================
        out.write(image_bgr)

        # =========================
        # Display (RESIZED only for screen)
        # =========================
        display_frame = cv2.resize(image_bgr, (960, 540))
        cv2.imshow("MediaPipe Keypoints Visualization", display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# =========================
# Cleanup (AFTER loop)
# =========================
cap.release()
out.release()
cv2.destroyAllWindows()

print("✅ Keypoints video saved as keypoints_overlay.mp4")
