from collections import deque
import numpy as np


class SequenceBuffer:
    """
    Maintains rolling gesture sequence.
    """

    def __init__(self, sequence_length=30, feature_dim=126):

        self.sequence_length = sequence_length
        self.feature_dim = feature_dim

        self.buffer = deque(maxlen=sequence_length)

    def add_frame(self, landmarks):

        self.buffer.append(landmarks)

    def is_full(self):

        return len(self.buffer) == self.sequence_length

    def get_sequence(self):

        if not self.is_full():
            return None

        return np.array(self.buffer, dtype=np.float32)

    def clear(self):

        self.buffer.clear()