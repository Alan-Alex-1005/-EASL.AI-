import numpy as np


class LandmarkExtractor:
    """
    Extract and normalize MediaPipe hand landmarks.
    """

    def __init__(self):
        self.num_landmarks = 21
        self.coords = 3

    def extract(self, hand_landmarks):
        """
        Convert MediaPipe landmarks into numpy array.
        """

        landmarks = []

        for lm in hand_landmarks.landmark:
            landmarks.extend([lm.x, lm.y, lm.z])

        return np.array(landmarks, dtype=np.float32)

    def normalize(self, landmarks):
        """
        Normalize landmarks for:
        - translation invariance
        - scale invariance
        """

        landmarks = landmarks.reshape(21, 3)

        # Wrist = landmark 0
        wrist = landmarks[0]

        # Translation normalization
        landmarks = landmarks - wrist

        # Scale normalization
        max_value = np.max(np.abs(landmarks))

        if max_value > 0:
            landmarks = landmarks / max_value

        return landmarks.flatten()