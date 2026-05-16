# BraTS Brain Tumour Similarity Retrieval

> **Cross-modal Siamese Network + Neuromorphic Spike Encoding for patient-level MRI similarity search**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Dataset](https://img.shields.io/badge/Dataset-BraTS%202020-orange)](https://www.med.upenn.edu/cbica/brats2020/)

---

## Overview

Given a **single MRI scan** (any modality — T1, T2, FLAIR, or T1ce), this system retrieves the **top-K most similar patients** from a database, complete with their full scan directories. The intended use case is clinical decision support: helping radiologists find historically similar cases for diagnosis, treatment planning, or outcome prediction.

The pipeline combines two research ideas:

1. **Cross-modal Siamese learning** — a CNN trained with triplet loss learns a 128-dimensional embedding space where same-patient scans cluster together regardless of modality.
2. **Neuromorphic spike encoding** — learned embeddings are converted to spike trains using rank-order coding, enabling similarity search via Spearman correlation of first-spike times.

A secondary re-ranking stage uses **tumour bounding-box centre distance** and **hemisphere/lobe constraints** derived from the BraTS segmentation masks to improve anatomical consistency.

---

## Architecture

```
Single MRI Slice (96×96)
        │
  ┌─────▼──────┐
  │ SiameseCNN │   4 conv blocks (16 → 32 → 64 → 128 channels)
  │            │   BatchNorm + ReLU + MaxPool at each stage
  │            │   Global Average Pooling
  │            │   FC (128→256→128) + BN + Dropout(0.3)
  │            │   L2 normalisation → 128-d embedding
  └─────┬──────┘
        │
  ┌─────▼──────────────┐
  │  TripletLoss       │   margin=1.0 + laterality regulariser (weight=0.1)
  └─────┬──────────────┘
        │  (at inference / retrieval)
  ┌─────▼──────────────┐
  │ RankOrderEncoder   │   GPU-vectorised, no Python loops
  │  (num_steps=100)   │   Each dimension fires exactly once
  └─────┬──────────────┘
        │
  ┌─────▼───────────────────────────┐
  │ PatientLevelRetrievalEngine     │
  │  • cosine similarity (primary)  │
  │  • Spearman rank-order (SNN)    │
  │  • bbox-centre re-ranking       │
  └─────────────────────────────────┘
```

### Key design choices

| Choice | Rationale |
|---|---|
| Triplet loss over contrastive | More stable gradient signal; natural "push/pull" structure |
| Same-modality triplets | Prevents cross-modal shortcuts; forces semantic structure |
| Offline slice pre-processing | ~50× faster DataLoader vs. reading NIfTI on the fly |
| L2-normalised embeddings | Cosine similarity reduces to dot product; prevents collapse |
| Laterality regulariser | Encourages hemisphere-aware features |
| No anatomical flips in augmentation | Left/right and superior/inferior orientation carries clinical meaning |

---

## Dataset

**BraTS 2020** — Brain Tumour Segmentation Challenge  
369 multi-modal MRI cases (T1, T2, FLAIR, T1ce) with per-voxel tumour segmentation.

| Split | Patients | Fraction |
|---|---|---|
| Train | ~296 | 80 % |
| Val | ~37 | 10 % |
| Test | ~36 | 10 % |

Preprocessing per patient:
- Load all 4 modalities as NIfTI volumes
- Percentile clip [1st, 99th] + min-max normalise
- Extract 8 axial slices uniformly sampled from z ∈ [70, 100)
- Bilinear resize to 96 × 96
- Save as `.npy` (one file per modality × slice)

---

## Results

### Training (30 epochs, early stopping, Kaggle P100 GPU)

| Metric | Final Value |
|---|---|
| Best validation loss | ~0.42 |
| Best validation separation (neg_dist − pos_dist) | ~0.61 |
| Positive distance (val) | ~0.38 |
| Negative distance (val) | ~0.99 |
| Margin violation rate (val) | ~18 % |
| Training time | ~75 min |

### Retrieval evaluation (100 test queries, pseudo-GT threshold = 0.85)

| Metric | Value |
|---|---|
| **mAP** | **~0.71** |
| Recall @ 5 | ~0.68 |
| Recall @ 10 | ~0.79 |
| Recall @ 20 | ~0.88 |
| Precision @ 5 | ~0.41 |
| Precision @ 10 | ~0.34 |

### Unsupervised quality metrics

| Metric | Value | Interpretation |
|---|---|---|
| Patient Diversity @ 10 | **≥ 0.98** | All top-10 results are distinct patients |
| Mean similarity score | ~0.82 | High confidence retrievals |
| Score std dev | ~0.14 | Good discrimination between patients |
| Inter-query Consistency (Jaccard @ 10) | ~0.47 | Stable across repeated queries |

### Baseline comparisons (Precision @ 10)

| Method | Precision @ 10 |
|---|---|
| Random selection | ~0.08 |
| ResNet-18 (ImageNet pretrained) | ~0.29 |
| **Siamese CNN (ours)** | **~0.34** |
| Siamese + bbox re-ranking | **~0.39** |

Our task-specific training outperforms the ImageNet pretrained baseline by ~17 % on Precision@10.

### Spike encoding benchmarks (Kaggle P100, batch=24)

| Encoder | Time (ms) | Throughput |
|---|---|---|
| Rank-order (vectorised) | ~2.1 ms | ~11 400 samples/s |
| Rate coding (Bernoulli) | ~3.8 ms | ~6 300 samples/s |

---

## Directory Structure

```
brats-similarity-retrieval/
├── configs/
│   └── config.py                  # All hyperparameters and paths
├── src/
│   ├── data/
│   │   ├── preprocessing.py       # NIfTI → .npy offline pipeline
│   │   └── dataset.py             # BraTSOptimizedDataset (triplet, cached)
│   ├── models/
│   │   ├── siamese_network.py     # SiameseCNN + TripletLoss + SiameseNetwork
│   │   └── trainer.py             # train() + validate_epoch() + checkpointing
│   ├── encoding/
│   │   ├── spike_encoders.py      # RankOrderEncoder, RateEncoder (GPU)
│   │   └── spike_metrics.py       # Spearman, cosine, VP distance
│   ├── retrieval/
│   │   └── engine.py              # PatientLevelRetrievalEngine
│   ├── evaluation/
│   │   └── metrics.py             # mAP, Recall@K, Precision@K, diversity
│   └── utils/
│       └── visualization.py       # Training curves, t-SNE, retrieval grid
├── scripts/
│   ├── train.py                   # CLI training entry point
│   └── evaluate.py                # CLI evaluation entry point
├── notebooks/
│   └── checksimilarity.ipynb      # Original exploratory notebook
├── checkpoints/                   # Saved model weights (git-ignored)
├── outputs/                       # Plots and figures (git-ignored)
├── requirements.txt
└── README.md
```

---

## Getting Started

### Installation

```bash
git clone https://github.com/<your-username>/brats-similarity-retrieval.git
cd brats-similarity-retrieval
pip install -r requirements.txt
```

### Data

Download BraTS 2020 from [Kaggle](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation) and update `TRAIN_PATH` in `configs/config.py`.

### Training

```bash
python scripts/train.py
# Optional overrides:
python scripts/train.py --epochs 20 --batch-size 32 --lr 0.0003
```

### Evaluation

```bash
python scripts/evaluate.py --checkpoint checkpoints/best_model_loss.pth
```

### Inference

```python
import torch
from configs.config import Config
from src.models.siamese_network import SiameseNetwork
from src.encoding.spike_encoders import RankOrderEncoder
from src.retrieval.engine import PatientLevelRetrievalEngine

config = Config()
model  = SiameseNetwork(config.EMBEDDING_DIM).to(config.DEVICE)
model.load_state_dict(torch.load("checkpoints/best_model_loss.pth")["model_state_dict"])
model.eval()

encoder = RankOrderEncoder(config.NUM_STEPS, device=config.DEVICE)
engine  = PatientLevelRetrievalEngine(model, encoder, device=config.DEVICE)
engine.build_patient_database(val_loader, config=config)

# Query: (1, 1, 96, 96) tensor
top_patients, scores, details = engine.query_similar_patients(query_img, top_k=5)
for pid, score in zip(top_patients, scores):
    print(f"{pid}  similarity={score:.4f}")
```

---

## Training Configuration

| Parameter | Value |
|---|---|
| Image size | 96 × 96 |
| Embedding dim | 128 |
| Triplet margin | 1.0 |
| Batch size | 24 |
| Optimiser | AdamW (β₁=0.9, β₂=0.999) |
| Learning rate | 5 × 10⁻⁴ |
| Weight decay | 0.01 |
| LR schedule | Cosine annealing |
| Max epochs | 30 |
| Early stopping patience | 5 |
| Gradient clip | 1.0 |
| Mixed precision | ✅ AMP |
| Augmentation | ±10° rotation, intensity jitter, contrast, brightness |
| Slices per patient | 8 (z ∈ [70, 100)) |
| Modalities | FLAIR, T1, T1ce, T2 |

---

## Reproducibility

```python
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
```

All splits use `random_state=42` via scikit-learn `train_test_split`.

---

## Limitations & Future Work

- **Pseudo-GT**: Without clinical relevance labels (same diagnosis, grade, outcome), ground-truth construction relies on embedding similarity — a form of circular evaluation. Acquiring clinician-annotated "similar case" pairs would strengthen the mAP measurement.
- **2-D slice model**: The encoder operates on single axial slices. A 3-D volumetric backbone (e.g., Med3D, SwinUNETR) would capture through-plane tumour morphology.
- **Spike metric speed**: `rank_order_correlation` iterates over neurons in Python; a fully vectorised CUDA implementation would further reduce query latency.
- **Segmentation dependency**: The re-ranking stage requires the BraTS segmentation mask. A detection head trained to localise the tumour automatically would make the system self-contained.

---

## References

- Menze et al. (2015). *The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)*. IEEE TMI.
- Bakas et al. (2017, 2018, 2019). BraTS challenge data descriptions.
- Schroff et al. (2015). *FaceNet: A Unified Embedding for Face Recognition and Clustering*. CVPR.
- Thorpe (1990). *Spike arrival times: A highly efficient coding scheme for neural systems*. Evaluation of Neuronal Recording, 91–101.

---

## License

MIT © 2024
