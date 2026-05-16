"""
Offline preprocessing: normalise NIfTI volumes and cache 2-D slices to disk.
Running this once gives a ~50× speed-up over loading raw NIfTI files at
training time.
"""

import os

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


# ── Volume-level helpers ─────────────────────────────────────────────────────

def normalize_volume(volume: np.ndarray) -> np.ndarray:
    """Percentile-clip then min-max normalize a 3-D MRI volume."""
    volume = volume.astype(np.float32)
    mask = volume > volume.mean() * 0.1
    if mask.sum() > 0:
        p1, p99 = np.percentile(volume[mask], [1, 99])
        volume = np.clip(volume, p1, p99)
        volume = (volume - p1) / (p99 - p1 + 1e-8)
    else:
        v_min, v_max = volume.min(), volume.max()
        volume = (volume - v_min) / (v_max - v_min + 1e-8)
    return volume


def extract_and_resize_slice(
    volume: np.ndarray,
    slice_idx: int,
    target_size: tuple,
) -> np.ndarray:
    """Extract one axial slice and bilinearly resize it."""
    slice_2d = volume[:, :, slice_idx]
    tensor = torch.from_numpy(slice_2d).unsqueeze(0).unsqueeze(0).float()
    resized = F.interpolate(tensor, size=target_size, mode="bilinear", align_corners=False)
    return resized.squeeze().numpy()


# ── Tumour metadata ──────────────────────────────────────────────────────────

def extract_tumor_metadata(seg_volume: np.ndarray, slice_idx: int) -> dict:
    """
    Derive tumour location information from a segmentation volume.

    Returns a dict with keys:
        has_tumor, hemisphere, centroid, size, lobe
    """
    seg_slice = seg_volume[:, :, slice_idx]
    tumor_pixels = np.argwhere(seg_slice > 0)

    empty = {"has_tumor": False, "hemisphere": None, "centroid": None, "size": 0, "lobe": None}
    if len(tumor_pixels) < 100:
        return empty

    centroid_y, centroid_x = tumor_pixels.mean(axis=0)
    size = len(tumor_pixels)

    midline_x = seg_slice.shape[0] / 2
    left_px = np.sum(tumor_pixels[:, 0] < midline_x)
    right_px = np.sum(tumor_pixels[:, 0] >= midline_x)

    if left_px > 0.7 * size:
        hemisphere = "left"
    elif right_px > 0.7 * size:
        hemisphere = "right"
    else:
        hemisphere = "bilateral"

    y_norm = centroid_y / seg_slice.shape[1]
    if y_norm < 0.25:
        lobe = "frontal"
    elif y_norm < 0.42:
        lobe = "parietal"
    elif y_norm < 0.58:
        lobe = "temporal"
    else:
        lobe = "occipital"

    return {
        "has_tumor": True,
        "hemisphere": hemisphere,
        "centroid": (centroid_x, centroid_y),
        "size": size,
        "lobe": lobe,
    }


# ── Dataset-level preprocessing ──────────────────────────────────────────────

def preprocess_dataset(base_path: str, patient_ids: list, config) -> None:
    """
    Load every patient's NIfTI volumes, normalise them, extract a fixed set
    of axial slices, and save each slice as a .npy file.

    This is a one-time operation; subsequent DataLoader calls read from disk.
    """
    os.makedirs(config.PREPROCESSED_PATH, exist_ok=True)

    print(f"\n{'='*70}")
    print("OFFLINE PREPROCESSING – EXTRACTING ALL SLICES")
    print(f"{'='*70}")
    print(f"Patients : {len(patient_ids)}")
    print(f"Output   : {config.PREPROCESSED_PATH}")
    print(f"{'='*70}\n")

    slice_indices = np.linspace(
        config.SLICE_RANGE[0],
        config.SLICE_RANGE[1] - 1,
        config.SLICES_PER_PATIENT,
        dtype=int,
    )

    for patient_id in tqdm(patient_ids, desc="Preprocessing patients"):
        patient_path = os.path.join(base_path, patient_id)
        patient_save_dir = os.path.join(config.PREPROCESSED_PATH, patient_id)
        os.makedirs(patient_save_dir, exist_ok=True)

        for modality in config.MODALITIES:
            try:
                file_path = os.path.join(patient_path, f"{patient_id}_{modality}.nii")
                volume = nib.load(file_path).get_fdata()
                volume = normalize_volume(volume)

                for s_idx in slice_indices:
                    slice_2d = extract_and_resize_slice(volume, s_idx, config.IMG_SIZE)
                    save_path = os.path.join(
                        patient_save_dir, f"{modality}_slice_{s_idx}.npy"
                    )
                    np.save(save_path, slice_2d)

            except Exception as exc:
                print(f"  Warning: {patient_id}/{modality} – {exc}")

    print(f"\n✅ Preprocessing complete. Slices saved to {config.PREPROCESSED_PATH}")
