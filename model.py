"""Fully connected autoencoder architecture for 8x8 handwritten digits."""
from __future__ import annotations
import torch
from torch import nn
class DigitAutoencoder(nn.Module):
    """Symmetric fully connected autoencoder mapping 64 pixels -> latent_dim -> 64 pixels.
    Architecture:
        Encoder: Linear(64, hidden_dim) -> ReLU -> Linear(hidden_dim, latent_dim)
        Decoder: Linear(latent_dim, hidden_dim) -> ReLU -> Linear(hidden_dim, 64) -> Sigmoid
    Design choices:
        - ReLU hidden activations introduce nonlinearity and avoid vanishing gradients.
        - Linear bottleneck keeps the latent coordinates unconstrained (can take any real value).
        - Sigmoid output bounds reconstructions to (0, 1), matching inputs normalized by 1/16.
    """
    def __init__(
        self,
        input_dim: int = 64,
        hidden_dim: int = 32,
        latent_dim: int = 8,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0 or latent_dim <= 0:
            raise ValueError("input_dim, hidden_dim, and latent_dim must be positive integers.")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode normalized flattened images [batch, 64] to latent codes [batch, latent_dim]."""
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent codes [batch, latent_dim] back to pixel intensities [batch, 64]."""
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct input batch via encoder followed by decoder."""
        z = self.encode(x)
        return self.decode(z)

    def count_parameters(self) -> dict[str, int]:
        """Return trainable parameter counts for encoder, decoder, and full model."""
        encoder_params = sum(p.numel() for p in self.encoder.parameters() if p.requires_grad)
        decoder_params = sum(p.numel() for p in self.decoder.parameters() if p.requires_grad)
        return {
            "encoder": encoder_params,
            "decoder": decoder_params,
            "total": encoder_params + decoder_params,
        }


def build_autoencoder(latent_dim: int, hidden_dim: int = 32, input_dim: int = 64) -> DigitAutoencoder:
    """Factory helper to create a DigitAutoencoder with consistent defaults."""
    return DigitAutoencoder(input_dim=input_dim, hidden_dim=hidden_dim, latent_dim=latent_dim)


if __name__ == "__main__":
    print("DigitAutoencoder parameter counts (hidden_dim=32):")
    for d in (2, 8, 16):
        m = build_autoencoder(latent_dim=d)
        counts = m.count_parameters()
        print(
            f"  d={d:2d}: encoder={counts['encoder']:,}, "
            f"decoder={counts['decoder']:,}, total={counts['total']:,}"
        )
