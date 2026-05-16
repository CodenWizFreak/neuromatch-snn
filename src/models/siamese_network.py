"""
Siamese Network for cross-modal brain MRI similarity learning.

Architecture
------------
  SiameseCNN     – 4-block conv encoder → 128-d L2-normalised embedding
  TripletLoss    – standard margin loss + laterality regulariser
  SiameseNetwork – combines encoder + loss, exposes get_embedding()
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Encoder ──────────────────────────────────────────────────────────────────

class SiameseCNN(nn.Module):
    """
    Collapse-resistant CNN encoder.

    Input  : (B, 1, 96, 96) grayscale MRI slice
    Output : (B, embedding_dim) L2-normalised embedding
    """

    def __init__(self, embedding_dim: int = 128, dropout: float = 0.3):
        super().__init__()

        def conv_block(in_ch, out_ch, pool=True):
            layers = [
                nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            ]
            if pool:
                layers.append(nn.MaxPool2d(2, 2))
            return nn.Sequential(*layers)

        self.conv1 = conv_block(1,  16)   # 96 → 48
        self.conv2 = conv_block(16, 32)   # 48 → 24
        self.conv3 = conv_block(32, 64)   # 24 → 12

        # block 4 – single conv pair + pool
        self.conv4 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),            # 12 → 6
        )

        # Learnable positional bias
        self.position_encoding = nn.Parameter(torch.randn(1, 128, 6, 6) * 0.01)

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(128, 256, bias=False),
            nn.BatchNorm1d(256), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = x + self.position_encoding
        x = self.gap(x).view(x.size(0), -1)
        return F.normalize(self.fc(x), p=2, dim=1)


# ── Loss ─────────────────────────────────────────────────────────────────────

class TripletLoss(nn.Module):
    """
    Triplet margin loss with a laterality regularisation term.

    The laterality term gently penalises embeddings where the left/right
    halves carry identical information, nudging the model towards
    hemisphere-aware representations.
    """

    def __init__(self, margin: float = 1.0, laterality_weight: float = 0.1):
        super().__init__()
        self.margin = margin
        self.laterality_weight = laterality_weight

    def forward(self, anchor, positive, negative):
        pos_dist = (anchor - positive).pow(2).sum(1).sqrt()
        neg_dist = (anchor - negative).pow(2).sum(1).sqrt()

        losses = F.relu(pos_dist - neg_dist + self.margin)
        triplet_loss = losses.mean()

        # Laterality regulariser
        mid = anchor.shape[1] // 2
        lat_loss = -torch.abs((anchor[:, :mid] - anchor[:, mid:]).mean())
        total_loss = triplet_loss + self.laterality_weight * lat_loss

        metrics = {
            "pos_dist": pos_dist.mean().item(),
            "neg_dist": neg_dist.mean().item(),
            "margin_violations": (losses > 0).float().mean().item(),
            "mean_separation": (neg_dist - pos_dist).mean().item(),
        }
        return total_loss, metrics


# ── Full model ───────────────────────────────────────────────────────────────

class SiameseNetwork(nn.Module):
    """
    Convenience wrapper that owns the encoder and the loss function.

    forward() returns embeddings, scalar loss, and a metrics dict.
    get_embedding() is used at inference / retrieval time.
    """

    def __init__(self, embedding_dim: int = 128, margin: float = 1.0, dropout: float = 0.3):
        super().__init__()
        self.embedding_net = SiameseCNN(embedding_dim, dropout)
        self.triplet_loss = TripletLoss(margin)

    def forward(self, anchor, positive, negative):
        a_emb = self.embedding_net(anchor)
        p_emb = self.embedding_net(positive)
        n_emb = self.embedding_net(negative)
        loss, metrics = self.triplet_loss(a_emb, p_emb, n_emb)
        return (a_emb, p_emb, n_emb), loss, metrics

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        return self.embedding_net(x)
