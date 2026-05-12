import cv2
import torch
import numpy as np
import mediapipe as mp

from hand_tracking.landmark_extractor import LandmarkExtractor
from inference.sequence_buffer import SequenceBuffer
from models.gesture_transformer import GestureTransformer


# -----------------------------
# MediaPipe Setup
# -----------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
)

# -----------------------------
# Landmark Extractor
# -----------------------------
extractor = LandmarkExtractor()

# -----------------------------
# Sequence Buffer
# -----------------------------
buffer = SequenceBuffer(
    sequence_length=30,
    feature_dim=126
)

# -----------------------------
# Transformer Model
# -----------------------------
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = GestureTransformer(
    input_dim=126,
    hidden_dim=256,
    num_heads=8,
    num_layers=4,
    num_classes=10,
    sequence_length=30
)

model.to(device)
model.eval()

# -----------------------------
# Dummy Gesture Labels
# -----------------------------
labels = [
    "HELLO",
    "THANK YOU",
    "YES",
    "NO",
    "PLEASE",
    "HELP",
    "WATER",
    "STOP",
    "LOVE",
    "GOOD"
]

# -----------------------------
# Webcam
# -----------------------------
cap = cv2.VideoCapture(0)

print("Starting real-time gesture recognition...")
print("Press Q to quit")

while True:

    success, frame = cap.read()

    if not success:
        print("Camera error")
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    feature_vector = np.zeros(126, dtype=np.float32)

    # -----------------------------
    # Hand Detection
    # -----------------------------
    if results.multi_hand_landmarks:

        hand_vectors = []

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            landmarks = extractor.extract(hand_landmarks)

            landmarks = extractor.normalize(landmarks)

            hand_vectors.append(landmarks)

        # Combine two hands
        if len(hand_vectors) == 1:

            feature_vector[:63] = hand_vectors[0]

        elif len(hand_vectors) >= 2:

            feature_vector[:63] = hand_vectors[0]
            feature_vector[63:] = hand_vectors[1]

    # -----------------------------
    # Add frame to buffer
    # -----------------------------
    buffer.add_frame(feature_vector)

    # -----------------------------
    # Predict gesture
    # -----------------------------
    if buffer.is_full():

        sequence = buffer.get_sequence()

        x = torch.tensor(
            sequence,
            dtype=torch.float32
        ).unsqueeze(0).to(device)

        with torch.no_grad():

            output = model(x)

            probs = torch.softmax(output, dim=1)

            pred = torch.argmax(probs, dim=1).item()

            confidence = probs[0][pred].item()

        gesture = labels[pred]

        # -----------------------------
        # Display prediction
        # -----------------------------
        cv2.putText(
            frame,
            f"{gesture} ({confidence:.2f})",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    # -----------------------------
    # Display buffer status
    # -----------------------------
    cv2.putText(
        frame,
        f"Buffer: {len(buffer.buffer)}/30",
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    cv2.imshow(
        "AI Sign Language Recognition",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()