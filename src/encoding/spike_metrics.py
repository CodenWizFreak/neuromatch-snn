"""
Spike-train distance / similarity metrics used by the retrieval engine.

All methods operate on (D, T) spike-train tensors returned by the encoders.
"""

import numpy as np
import torch
from scipy.stats import spearmanr


class SpikeDistanceMetrics:
    """Collection of static metric methods."""

    @staticmethod
    def rank_order_correlation(spikes1: torch.Tensor, spikes2: torch.Tensor) -> float:
        """
        Spearman correlation between first-spike-time vectors.
        Best suited to rank-order coded spike trains.
        """
        num_neurons, num_steps = spikes1.shape

        fst1 = torch.zeros(num_neurons, device=spikes1.device)
        fst2 = torch.zeros(num_neurons, device=spikes2.device)

        for n in range(num_neurons):
            t1 = torch.where(spikes1[n] == 1.0)[0]
            t2 = torch.where(spikes2[n] == 1.0)[0]
            fst1[n] = t1[0].item() if len(t1) > 0 else num_steps
            fst2[n] = t2[0].item() if len(t2) > 0 else num_steps

        corr, _ = spearmanr(fst1.cpu().numpy(), fst2.cpu().numpy())
        return float(corr) if not np.isnan(corr) else 0.0

    @staticmethod
    def cosine_spike_similarity(spikes1: torch.Tensor, spikes2: torch.Tensor) -> float:
        """Cosine similarity between flattened spike trains (fast baseline)."""
        v1 = spikes1.flatten()
        v2 = spikes2.flatten()
        norm1, norm2 = torch.norm(v1), torch.norm(v2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return (torch.dot(v1, v2) / (norm1 * norm2)).item()

    @staticmethod
    def spike_time_correlation(
        spikes1: torch.Tensor, spikes2: torch.Tensor, time_window: int = 5
    ) -> float:
        """Fraction of spikes that coincide within ±time_window steps."""
        coincidences = 0
        total_spikes = 0
        for n in range(spikes1.shape[0]):
            t1 = torch.where(spikes1[n] == 1.0)[0]
            t2 = torch.where(spikes2[n] == 1.0)[0]
            if len(t1) == 0 and len(t2) == 0:
                continue
            total_spikes += max(len(t1), len(t2))
            for spike in t1:
                if any(abs(spike - t) <= time_window for t in t2):
                    coincidences += 1
        return coincidences / total_spikes if total_spikes > 0 else 0.0

    @staticmethod
    def victor_purpura_distance(
        spikes1: torch.Tensor, spikes2: torch.Tensor, q: float = 0.5
    ) -> float:
        """Approximate Victor-Purpura cost distance (neuron-averaged)."""
        distances = []
        for n in range(spikes1.shape[0]):
            t1 = torch.where(spikes1[n] == 1.0)[0].float()
            t2 = torch.where(spikes2[n] == 1.0)[0].float()
            if len(t1) == 0 and len(t2) == 0:
                distances.append(0.0)
            elif len(t1) == 0:
                distances.append(float(len(t2)))
            elif len(t2) == 0:
                distances.append(float(len(t1)))
            else:
                min_dist = torch.cdist(t1.unsqueeze(1), t2.unsqueeze(1)).min().item()
                distances.append(min_dist * q + abs(len(t1) - len(t2)))
        return float(np.mean(distances))
