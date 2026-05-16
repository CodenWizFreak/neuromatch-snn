"""
Patient-Level Retrieval Engine.

Given a single query MRI slice, returns the top-K most similar *patients*
(each represented by their full scan directory).

Two retrieval modes
-------------------
  Embedding cosine   – fast and typically more accurate
  Spike Spearman     – neuromorphic rank-order correlation (experimental)

A third mode with anatomical constraints (hemisphere / lobe matching)
and bounding-box centre distance re-ranking is also provided.
"""

import os

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.distance import euclidean
from tqdm import tqdm

from src.data.preprocessing import extract_tumor_metadata
from src.encoding.spike_metrics import SpikeDistanceMetrics


# ── Bounding-box helper ───────────────────────────────────────────────────────

def get_tumor_bbox_from_scan(scan_slice: np.ndarray, seg_slice: np.ndarray,
                              threshold_percentile: int = 85):
    """
    Derive a tumour bounding box from a paired scan and segmentation slice.

    Falls back to intensity thresholding when the segmentation contains
    fewer than 100 tumour pixels.

    Returns
    -------
    bbox   : (x_min, x_max, y_min, y_max) or None
    center : (cx, cy) or None
    """
    seg_pixels = np.argwhere(seg_slice > 0)

    if len(seg_pixels) < 100:
        threshold = np.percentile(scan_slice, threshold_percentile)
        bright_px = np.argwhere(scan_slice > threshold)
        if len(bright_px) < 100:
            return None, None
        y_c, x_c = bright_px[:, 0], bright_px[:, 1]
    else:
        y_c, x_c = seg_pixels[:, 0], seg_pixels[:, 1]

    bbox   = (x_c.min(), x_c.max(), y_c.min(), y_c.max())
    center = (x_c.mean(), y_c.mean())
    return bbox, center


def detect_tumor_hemisphere(patient_id: str, base_path: str) -> str | None:
    """Load the segmentation mask and decide 'left' | 'right' | 'bilateral'."""
    try:
        seg = nib.load(os.path.join(base_path, patient_id, f"{patient_id}_seg.nii")).get_fdata()
        mid = seg.shape[0] // 2
        s = seg[:, :, seg.shape[2] // 3 : 2 * seg.shape[2] // 3]
        left, right, total = s[:mid].sum(), s[mid:].sum(), (s > 0).sum()
        if total < 100:
            return None
        if left > 0.8 * total:
            return "left"
        if right > 0.8 * total:
            return "right"
        return "bilateral"
    except Exception:
        return None


# ── Main engine ───────────────────────────────────────────────────────────────

class PatientLevelRetrievalEngine:
    """
    Index a set of patients, then answer "who is most similar?" queries.

    Usage
    -----
    engine = PatientLevelRetrievalEngine(model, rank_encoder)
    engine.build_patient_database(val_loader)
    top_ids, scores, details = engine.query_similar_patients(query_img, top_k=5)
    """

    def __init__(self, siamese_model, encoder, distance_metric="rank_order", device="cuda"):
        self.siamese_model   = siamese_model
        self.encoder         = encoder
        self.distance_metric = distance_metric
        self.device          = device
        self.metrics         = SpikeDistanceMetrics()

        self.patient_embeddings: dict = {}
        self.patient_spikes: dict     = {}
        self.patient_metadata: dict   = {}

        self.siamese_model.eval()

    # ── Indexing ──────────────────────────────────────────────────────────────

    def build_patient_database(self, dataloader, config=None, max_patients: int = None) -> None:
        """Populate per-patient embedding and spike-train lists from a DataLoader."""
        print(f"\n{'='*70}\nBUILDING PATIENT-LEVEL RETRIEVAL DATABASE\n{'='*70}")

        self.patient_embeddings.clear()
        self.patient_spikes.clear()
        self.patient_metadata.clear()

        mixed = getattr(config, "MIXED_PRECISION", False) if config else False

        with torch.no_grad():
            for batch_idx, (images, _, _, patients) in enumerate(
                tqdm(dataloader, desc="Indexing")
            ):
                images = images.to(self.device)
                with torch.amp.autocast("cuda", enabled=mixed):
                    embeddings = self.siamese_model.get_embedding(images)
                spikes = self.encoder.encode(embeddings)

                for i in range(embeddings.shape[0]):
                    pid = patients[i]
                    if pid not in self.patient_embeddings:
                        self.patient_embeddings[pid] = []
                        self.patient_spikes[pid]     = []
                        self.patient_metadata[pid]   = {"num_samples": 0}
                    self.patient_embeddings[pid].append(embeddings[i].cpu())
                    self.patient_spikes[pid].append(spikes[i].cpu())
                    self.patient_metadata[pid]["num_samples"] += 1

                if max_patients and len(self.patient_embeddings) >= max_patients:
                    break

        n = len(self.patient_embeddings)
        total = sum(m["num_samples"] for m in self.patient_metadata.values())
        print(f"✅ Indexed {n} patients ({total} samples, avg {total/n:.1f}/patient)")

    # ── Query ─────────────────────────────────────────────────────────────────

    def query_similar_patients(
        self,
        query_image: torch.Tensor,
        top_k: int = 10,
        aggregation: str = "mean",
        use_embeddings: bool = True,
        config=None,
    ):
        """
        Retrieve the top-K most similar patients for a single query image.

        Parameters
        ----------
        query_image   : (1, 1, H, W) tensor on any device
        top_k         : number of patients to return
        aggregation   : how to aggregate per-sample scores ('mean'|'max'|'median')
        use_embeddings: True → cosine similarity; False → spike Spearman

        Returns
        -------
        patient_ids   : list[str]
        scores        : list[float]
        details       : list[dict]
        """
        mixed = getattr(config, "MIXED_PRECISION", False) if config else False

        with torch.no_grad():
            query_image = query_image.to(self.device)
            with torch.amp.autocast("cuda", enabled=mixed):
                q_emb = self.siamese_model.get_embedding(query_image).squeeze(0)
            q_emb_norm = F.normalize(q_emb, p=2, dim=0)
            if not use_embeddings:
                q_spikes = self.encoder.encode(q_emb)

        agg_fn = {"mean": np.mean, "max": np.max, "min": np.min, "median": np.median}.get(
            aggregation, np.mean
        )

        patient_scores = {}
        for pid in self.patient_embeddings:
            sims = []
            if use_embeddings:
                for emb in self.patient_embeddings[pid]:
                    norm = F.normalize(emb.to(self.device), p=2, dim=0)
                    sims.append(torch.dot(q_emb_norm, norm).item())
            else:
                for spk in self.patient_spikes[pid]:
                    sims.append(self.metrics.rank_order_correlation(q_spikes, spk))
            patient_scores[pid] = float(agg_fn(sims))

        sorted_pats = sorted(patient_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        ids    = [p[0] for p in sorted_pats]
        scores = [p[1] for p in sorted_pats]
        details = [
            {"patient_id": pid, "similarity": sc,
             "num_samples": self.patient_metadata[pid]["num_samples"]}
            for pid, sc in sorted_pats
        ]
        return ids, scores, details

    # ── Distance-aware re-ranking ─────────────────────────────────────────────

    def distance_aware_retrieval(
        self,
        query_image: torch.Tensor,
        base_path: str,
        query_patient: str,
        config,
        top_k: int = 10,
        candidate_k: int = 50,
        embedding_weight: float = 0.4,
        distance_weight: float = 0.6,
    ) -> list[dict]:
        """
        Two-stage retrieval:
          1. Embedding cosine similarity to shortlist *candidate_k* patients.
          2. Re-rank by normalised bounding-box-centre Euclidean distance,
             enforcing same-hemisphere constraint.

        Returns a list of result dicts sorted by combined similarity.
        """
        # Stage 1 – shortlist
        candidates, emb_scores, _ = self.query_similar_patients(
            query_image, top_k=candidate_k, use_embeddings=True, config=config
        )

        # Query metadata
        q_dir  = os.path.join(base_path, query_patient)
        q_seg  = nib.load(os.path.join(q_dir, f"{query_patient}_seg.nii")).get_fdata()
        q_scan = nib.load(os.path.join(q_dir, f"{query_patient}_flair.nii")).get_fdata()

        q_meta = q_center = q_slice_idx = None
        for sl in range(config.SLICE_RANGE[0], config.SLICE_RANGE[1], 2):
            m = extract_tumor_metadata(q_seg, sl)
            if m["has_tumor"] and (q_meta is None or m["size"] > q_meta["size"]):
                q_meta       = m
                q_slice_idx  = sl
                _, q_center  = get_tumor_bbox_from_scan(q_scan[:, :, sl], q_seg[:, :, sl])

        if q_meta is None:
            return []

        results = []
        for pid, emb_score in zip(candidates, emb_scores):
            p_dir  = os.path.join(base_path, pid)
            p_seg_path  = os.path.join(p_dir, f"{pid}_seg.nii")
            p_scan_path = os.path.join(p_dir, f"{pid}_flair.nii")
            if not (os.path.exists(p_seg_path) and os.path.exists(p_scan_path)):
                continue

            p_seg  = nib.load(p_seg_path).get_fdata()
            p_scan = nib.load(p_scan_path).get_fdata()

            best = {"dist": float("inf"), "meta": None, "center": None, "bbox": None, "slice": None}
            for sl in range(config.SLICE_RANGE[0], config.SLICE_RANGE[1], 2):
                m = extract_tumor_metadata(p_seg, sl)
                if not m["has_tumor"] or m["hemisphere"] != q_meta["hemisphere"]:
                    continue
                bbox, center = get_tumor_bbox_from_scan(p_scan[:, :, sl], p_seg[:, :, sl])
                if center is None:
                    continue
                dist = euclidean(q_center, center)
                if dist < best["dist"]:
                    best.update(dist=dist, meta=m, center=center, bbox=bbox, slice=sl)

            if best["meta"] is None:
                continue

            lobe_bonus  = 0.15 if best["meta"]["lobe"] == q_meta["lobe"] else 0.0
            dist_sim    = 1.0 / (1.0 + best["dist"] / 150.0)
            combined    = min(emb_score * embedding_weight + dist_sim * distance_weight + lobe_bonus, 1.0)

            results.append({
                "patient_id":          pid,
                "embedding_score":     emb_score,
                "center_distance":     best["dist"],
                "distance_similarity": dist_sim,
                "combined_similarity": combined,
                "slice_idx":           best["slice"],
                "metadata":            best["meta"],
                "bbox":                best["bbox"],
                "center":              best["center"],
            })

        results.sort(key=lambda x: x["combined_similarity"], reverse=True)
        return results[:top_k]

    # ── Utility ───────────────────────────────────────────────────────────────

    def retrieve_patient_directory(self, patient_id: str, base_path: str):
        """Return (directory_path, list_of_nii_files) for a patient."""
        d = os.path.join(base_path, patient_id)
        if os.path.exists(d):
            files = [f for f in os.listdir(d) if f.endswith((".nii", ".nii.gz"))]
            return d, files
        return None, []
