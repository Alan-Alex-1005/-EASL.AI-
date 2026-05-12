import numpy as np
from inference.sequence_buffer import SequenceBuffer

buffer = SequenceBuffer()

# Simulate 30 frames
for i in range(30):

    fake_landmarks = np.random.rand(126)

    buffer.add_frame(fake_landmarks)

print("Buffer full:", buffer.is_full())

sequence = buffer.get_sequence()

print("Sequence shape:", sequence.shape)