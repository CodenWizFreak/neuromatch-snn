"""
scripts/evaluate.py
-------------------
Load a trained checkpoint and run the full evaluation suite:
  - Unsupervised metrics  (diversity, consistency, score distribution)
  - Recall@K / Precision@K / mAP  (pseudo-GT)
  - Random baseline comparison
  - ResNet-18 baseline comparison

Usage
-----
  python scripts/evaluate.py --checkpoint checkpoints/best_model_loss.pth
"""

import argparse
import os
import sys

import torch
import torchvision.models as tv_models
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from configs.config import Config
from src.data.dataset import BraTSOptimizedDataset
from src.encoding.spike_encoders import RankOrderEncoder, RateEncoder
from src.evaluation.metrics import (
    create_pseudo_ground_truth,
    evaluate_retrieval_metrics,
    evaluate_unsupervised,
    random_baseline_comparison,
)
from src.models.siamese_network import SiameseNetwork
from src.retrieval.engine import PatientLevelRetrievalEngine
from src.utils.visualization import plot_retrieval_summary


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate BraTS retrieval system")
    p.add_argument("--checkpoint", required=True, help="Path to .pth checkpoint")
    p.add_argument("--max-queries", type=int, default=100)
    p.add_argument("--top-k", nargs="+", type=int, default=[5, 10, 20])
    return p.parse_args()


def main():
    args = parse_args()
    config = Config()

    # ── Splits ────────────────────────────────────────────────────────────────
    all_patients = sorted([
        d for d in os.listdir(config.TRAIN_PATH)
        if os.path.isdir(os.path.join(config.TRAIN_PATH, d))
    ])
    _, temp_p = train_test_split(all_patients,
                                  test_size=config.VAL_SPLIT + config.TEST_SPLIT,
                                  random_state=config.RANDOM_STATE)
    val_p, test_p = train_test_split(temp_p,
                                      test_size=config.TEST_SPLIT / (config.VAL_SPLIT + config.TEST_SPLIT),
                                      random_state=config.RANDOM_STATE)

    loader_kwargs = dict(batch_size=config.BATCH_SIZE, num_workers=config.NUM_WORKERS,
                         pin_memory=config.PIN_MEMORY, prefetch_factor=2)
    val_ds  = BraTSOptimizedDataset(config.PREPROCESSED_PATH, val_p,  config, cache_in_memory=True)
    test_ds = BraTSOptimizedDataset(config.PREPROCESSED_PATH, test_p, config, cache_in_memory=True)
    val_loader  = DataLoader(val_ds,  shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)

    # ── Load model ────────────────────────────────────────────────────────────
    model = SiameseNetwork(config.EMBEDDING_DIM, config.MARGIN, config.DROPOUT).to(config.DEVICE)
    ckpt = torch.load(args.checkpoint, map_location=config.DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"✅ Loaded checkpoint from {args.checkpoint} (epoch {ckpt.get('epoch', '?')})")

    # ── Encoders & engine ─────────────────────────────────────────────────────
    rank_encoder = RankOrderEncoder(config.NUM_STEPS, device=config.DEVICE)
    engine = PatientLevelRetrievalEngine(model, rank_encoder, device=config.DEVICE)
    engine.build_patient_database(val_loader, config=config)

    # ── Pseudo ground truth ───────────────────────────────────────────────────
    ground_truth, _ = create_pseudo_ground_truth(engine, config.GT_SIMILARITY_THRESHOLD)

    # ── Metrics ───────────────────────────────────────────────────────────────
    unsup = evaluate_unsupervised(engine, test_loader, config, args.max_queries)
    ret   = evaluate_retrieval_metrics(engine, test_loader, config, ground_truth,
                                       args.top_k, args.max_queries)
    random_baseline_comparison(engine, test_loader, config, ground_truth, args.max_queries)

    # ── Dashboard ─────────────────────────────────────────────────────────────
    os.makedirs(config.OUTPUTS_DIR, exist_ok=True)
    plot_retrieval_summary(unsup, engine,
                           save_path=os.path.join(config.OUTPUTS_DIR, "retrieval_summary.png"))

    print("\n📊 FINAL RESULTS")
    print(f"  mAP            : {ret['mAP']:.4f}")
    print(f"  Precision@5    : {ret['precisions'].get(5, 'N/A')}")
    print(f"  Precision@10   : {ret['precisions'].get(10, 'N/A')}")
    print(f"  Diversity@10   : {unsup['diversity']:.4f}")
    print(f"  Consistency    : {unsup['consistency']:.4f}")


if __name__ == "__main__":
    main()
