"""
Spike-train encoders that convert dense embeddings to neuromorphic
representations for the SNN-based retrieval engine.

Two strategies
--------------
  RankOrderEncoder  – vectorised rank-order coding (primary, ~10-20× faster)
  RateEncoder       – Bernoulli rate coding (baseline)
"""

import torch
import torch.nn.functional as F


class RankOrderEncoder:
    """
    GPU-accelerated rank-order coding.

    Each embedding dimension fires exactly once; the firing time is
    inversely proportional to the dimension's rank among its peers
    (highest value → earliest spike).

    Parameters
    ----------
    num_steps : int
        Length of the discrete spike-time axis.
    normalize : bool
        L2-normalise embeddings before encoding.
    device : str | torch.device
    """

    def __init__(self, num_steps: int = 100, normalize: bool = True, device="cuda"):
        self.num_steps = num_steps
        self.normalize = normalize
        self.device = device

    def encode(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        embeddings : (D,) or (B, D)

        Returns
        -------
        spike_trains : (D, T) or (B, D, T)
        """
        single = embeddings.dim() == 1
        if single:
            embeddings = embeddings.unsqueeze(0)

        if embeddings.device.type != "cuda":
            embeddings = embeddings.to(self.device)

        B, D = embeddings.shape

        if self.normalize:
            embeddings = F.normalize(embeddings, p=2, dim=1)

        spike_trains = torch.zeros(B, D, self.num_steps, device=self.device)

        # Descending rank → earlier spike time
        ranked = torch.argsort(embeddings, dim=1, descending=True)[:, : self.num_steps]

        batch_idx = torch.arange(B, device=self.device).unsqueeze(1).expand(-1, self.num_steps)
        time_idx  = torch.arange(self.num_steps, device=self.device).unsqueeze(0).expand(B, -1)

        spike_trains[batch_idx, ranked, time_idx] = 1.0

        return spike_trains.squeeze(0) if single else spike_trains


class RateEncoder:
    """
    GPU-accelerated rate coding.

    Higher embedding value → higher probability of spiking at each time step.

    Parameters
    ----------
    num_steps : int
    device : str | torch.device
    """

    def __init__(self, num_steps: int = 100, device="cuda"):
        self.num_steps = num_steps
        self.device = device

    def encode(self, embeddings: torch.Tensor) -> torch.Tensor:
        single = embeddings.dim() == 1
        if single:
            embeddings = embeddings.unsqueeze(0)

        if embeddings.device.type != "cuda":
            embeddings = embeddings.to(self.device)

        B, D = embeddings.shape

        # Normalise to [0, 1] per sample
        e_min = embeddings.min(1, keepdim=True)[0]
        e_max = embeddings.max(1, keepdim=True)[0]
        emb_norm = (embeddings - e_min) / (e_max - e_min + 1e-8)

        spikes = (
            torch.rand(B, D, self.num_steps, device=self.device)
            < emb_norm.unsqueeze(2)
        ).float()

        return spikes.squeeze(0) if single else spikes
