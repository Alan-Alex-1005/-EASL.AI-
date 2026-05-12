import torch
import cv2
import mediapipe as mp

print("PyTorch:", torch.__version__)
print("OpenCV:", cv2.__version__)
print("MediaPipe:", mp.__version__)

print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("\n✅ CORE AI LIBRARIES WORKING!")