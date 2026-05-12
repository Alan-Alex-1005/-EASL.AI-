import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """
    Learnable positional encoding.
    """

    def __init__(self, sequence_length, hidden_dim):

        super().__init__()

        self.position_embedding = nn.Parameter(
            torch.randn(1, sequence_length, hidden_dim)
        )

    def forward(self, x):

        return x + self.position_embedding


class GestureTransformer(nn.Module):
    """
    Transformer model for sign language recognition.
    """

    def __init__(
        self,
        input_dim=126,
        hidden_dim=256,
        num_heads=8,
        num_layers=4,
        num_classes=10,
        sequence_length=30,
        dropout=0.3
    ):

        super().__init__()

        self.input_projection = nn.Linear(
            input_dim,
            hidden_dim
        )

        self.position_encoding = PositionalEncoding(
            sequence_length,
            hidden_dim
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        """
        x shape:
        (batch, sequence_length, input_dim)
        """

        x = self.input_projection(x)

        x = self.position_encoding(x)

        x = self.transformer(x)

        # Global average pooling
        x = x.mean(dim=1)

        x = self.dropout(x)

        output = self.classifier(x)

        return output