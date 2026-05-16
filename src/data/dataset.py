"""
PyTorch Dataset for BraTS 2020 – reads preprocessed .npy slice cache.

Triplet strategy
----------------
  Anchor   – random (patient, slice, modality)
  Positive – SAME patient, SAME modality, DIFFERENT slice
  Negative – DIFFERENT patient, SAME modality
"""

import os
import random

import numpy as np
import torch
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset
from tqdm import tqdm


class BraTSOptimizedDataset(Dataset):
    """
    In-memory cached dataset that emits (anchor, positive, negative, patient_id)
    triplets for Siamese / metric-learning training.

    Parameters
    ----------
    preprocessed_path : str
        Root directory produced by ``preprocess_dataset``.
    patient_ids : list[str]
        Patient IDs to include in this split.
    config : Config
        Global configuration object.
    augment : bool
        Apply intensity augmentation during ``__getitem__``.
    cache_in_memory : bool
        Pre-load all .npy files into RAM (recommended for Kaggle TPU/GPU).
    """

    def __init__(self, preprocessed_path, patient_ids, config,
                 augment=False, cache_in_memory=True):
        self.preprocessed_path = preprocessed_path
        self.patient_ids = patient_ids
        self.config = config
        self.augment = augment
        self.cache: dict = {}
        self.cache_in_memory = cache_in_memory

        self.patient_to_samples: dict = {}
        self.samples: list = []  # list of (patient_id, slice_idx_str)

        for patient_id in patient_ids:
            patient_dir = os.path.join(preprocessed_path, patient_id)
            if not os.path.exists(patient_dir):
                continue

            files = [f for f in os.listdir(patient_dir) if f.endswith(".npy")]
            slice_indices = list({
                f.split("_slice_")[1].replace(".npy", "")
                for f in files
                if "_slice_" in f and "_metadata" not in f
            })

            patient_samples = []
            for s_idx in slice_indices:
                self.samples.append((patient_id, s_idx))
                patient_samples.append(len(self.samples) - 1)
            self.patient_to_samples[patient_id] = patient_samples

        if cache_in_memory:
            self._warm_cache()

    # ── Cache ────────────────────────────────────────────────────────────────

    def _warm_cache(self) -> None:
        image_count = 0
        print(f"Caching {len(self.samples)} samples into memory …")
        for patient_id, slice_idx in tqdm(self.samples, desc="Caching"):
            for modality in self.config.MODALITIES:
                key = f"{patient_id}_{modality}_{slice_idx}"
                path = os.path.join(
                    self.preprocessed_path, patient_id,
                    f"{modality}_slice_{slice_idx}.npy"
                )
                if os.path.exists(path):
                    try:
                        data = np.load(path)
                        if isinstance(data, np.ndarray) and data.ndim == 2:
                            self.cache[key] = data
                            image_count += 1
                    except Exception:
                        pass
        print(f"✅ Cached {image_count} image slices.")

    # ── Loading helpers ──────────────────────────────────────────────────────

    def load_slice(self, patient_id: str, modality: str, slice_idx: str) -> np.ndarray:
        key = f"{patient_id}_{modality}_{slice_idx}"
        if key in self.cache:
            cached = self.cache[key]
            if isinstance(cached, np.ndarray):
                return cached
        path = os.path.join(
            self.preprocessed_path, patient_id,
            f"{modality}_slice_{slice_idx}.npy"
        )
        if os.path.exists(path):
            try:
                data = np.load(path)
                if isinstance(data, np.ndarray) and data.ndim == 2:
                    if self.cache_in_memory:
                        self.cache[key] = data
                    return data
            except Exception:
                pass
        return np.zeros(self.config.IMG_SIZE, dtype=np.float32)

    # ── Augmentation ─────────────────────────────────────────────────────────

    def _apply_augmentation(self, t: torch.Tensor, force_strong: bool = False) -> torch.Tensor:
        """Safe augmentations for axial brain MRI (no anatomical flips)."""
        if random.random() > 0.75 or force_strong:
            angle = random.uniform(-10, 10)
            t = TF.rotate(t, angle, fill=0)
        if random.random() > 0.5:
            strength = 0.15 if force_strong else 0.10
            t = t + torch.randn_like(t) * strength
        if random.random() > 0.6 or force_strong:
            factor = 0.7 + random.random() * 0.6
            t = torch.clamp(t * factor, 0, 1)
        return t

    # ── Dataset interface ────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.samples) * 2

    def __getitem__(self, idx):
        anchor_patient, anchor_slice = self.samples[idx % len(self.samples)]
        modality = random.choice(self.config.MODALITIES)

        # Positive: same patient, different slice (if available)
        patient_samples = [(pid, sl) for pid, sl in self.samples if pid == anchor_patient]
        if len(patient_samples) > 1:
            positives = [(pid, sl) for pid, sl in patient_samples if sl != anchor_slice]
            _, positive_slice = random.choice(positives) if positives else (anchor_patient, anchor_slice)
        else:
            positive_slice = anchor_slice

        # Negative: different patient
        other_patients = [p for p in self.patient_ids if p != anchor_patient]
        neg_patient = random.choice(other_patients)
        neg_indices = [i for i, (pid, _) in enumerate(self.samples) if pid == neg_patient]
        _, negative_slice = self.samples[random.choice(neg_indices)]

        a = torch.from_numpy(self.load_slice(anchor_patient, modality, anchor_slice)).unsqueeze(0).float()
        p = torch.from_numpy(self.load_slice(anchor_patient, modality, positive_slice)).unsqueeze(0).float()
        n = torch.from_numpy(self.load_slice(neg_patient, modality, negative_slice)).unsqueeze(0).float()

        if self.augment:
            seed = random.randint(0, 1_000_000)
            random.seed(seed);  a = self._apply_augmentation(a)
            random.seed(seed);  n = self._apply_augmentation(n)
            p = self._apply_augmentation(p, force_strong=(positive_slice == anchor_slice))

        return a, p, n, anchor_patient
