import mediapipe as mp

print("MediaPipe version:", mp.__version__)
print("Has solutions:", hasattr(mp, "solutions"))

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

print("Holistic loaded successfully")
