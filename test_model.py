import torch
from models.gesture_transformer import GestureTransformer

# Create model
model = GestureTransformer(
    input_dim=126,
    hidden_dim=256,
    num_heads=8,
    num_layers=4,
    num_classes=10,
    sequence_length=30
)

# Fake gesture sequence
x = torch.randn(1, 30, 126)

# Forward pass
output = model(x)

print("Output shape:", output.shape)

print("Prediction logits:")
print(output)