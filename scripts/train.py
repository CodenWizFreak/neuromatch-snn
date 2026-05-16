"""
scripts/train.py
----------------
End-to-end training script.

Usage
-----
  python scripts/train.py                      # defaults from Config
  python scripts/train.py --epochs 20          # override epochs
  python scripts/train.py --batch-size 32      # override batch size
"""

import argparse
import gc
import os
import sys

import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

# Make the project root importable regardless of working directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from configs.config import Config
from src.data.dataset import BraTSOptimizedDataset
from src.data.preprocessing import preprocess_dataset
from src.models.siamese_network import SiameseNetwork
from src.models.trainer import train
from src.utils.visualization import plot_training_history, plot_tsne_embeddings


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train BraTS Siamese Similarity Network")
    p.add_argument("--epochs",      type=int,   help="Override NUM_EPOCHS")
    p.add_argument("--batch-size",  type=int,   help="Override BATCH_SIZE")
    p.add_argument("--lr",          type=float, help="Override LEARNING_RATE")
    p.add_argument("--emb-dim",     type=int,   help="Override EMBEDDING_DIM")
    p.add_argument("--no-cache",    action="store_true", help="Disable in-memory cache")
    p.add_argument("--skip-tsne",   action="store_true", help="Skip t-SNE visualization")
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    config = Config()

    # Apply CLI overrides
    if args.epochs:     config.NUM_EPOCHS    = args.epochs
    if args.batch_size: config.BATCH_SIZE    = args.batch_size
    if args.lr:         config.LEARNING_RATE = args.lr
    if args.emb_dim:    config.EMBEDDING_DIM = args.emb_dim

    print(config)

    # ── Patient splits ────────────────────────────────────────────────────────
    all_patients = sorted([
        d for d in os.listdir(config.TRAIN_PATH)
        if os.path.isdir(os.path.join(config.TRAIN_PATH, d))
    ])
    print(f"\nTotal patients: {len(all_patients)}")

    train_p, temp_p = train_test_split(
        all_patients,
        test_size=(config.VAL_SPLIT + config.TEST_SPLIT),
        random_state=config.RANDOM_STATE,
    )
    val_p, test_p = train_test_split(
        temp_p,
        test_size=config.TEST_SPLIT / (config.VAL_SPLIT + config.TEST_SPLIT),
        random_state=config.RANDOM_STATE,
    )
    print(f"Split: train={len(train_p)}  val={len(val_p)}  test={len(test_p)}")

    # ── Preprocessing ─────────────────────────────────────────────────────────
    if (
        not os.path.exists(config.PREPROCESSED_PATH)
        or len(os.listdir(config.PREPROCESSED_PATH)) < len(all_patients)
    ):
        preprocess_dataset(config.TRAIN_PATH, all_patients, config)
    else:
        print(f"✅ Preprocessed data found at {config.PREPROCESSED_PATH}")

    # ── Datasets & DataLoaders ────────────────────────────────────────────────
    cache = not args.no_cache
    loader_kwargs = dict(
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        prefetch_factor=2,
    )

    train_ds = BraTSOptimizedDataset(config.PREPROCESSED_PATH, train_p, config,
                                     augment=True, cache_in_memory=cache)
    val_ds   = BraTSOptimizedDataset(config.PREPROCESSED_PATH, val_p,   config,
                                     augment=False, cache_in_memory=cache)

    train_loader = DataLoader(train_ds, shuffle=True,  **loader_kwargs)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kwargs)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = SiameseNetwork(
        embedding_dim=config.EMBEDDING_DIM,
        margin=config.MARGIN,
        dropout=config.DROPOUT,
    ).to(config.DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n✅ Model created: {total_params:,} parameters  device={config.DEVICE}")

    # ── Training ──────────────────────────────────────────────────────────────
    history = train(model, train_loader, val_loader, config)

    # ── Plots ─────────────────────────────────────────────────────────────────
    os.makedirs(config.OUTPUTS_DIR, exist_ok=True)
    plot_training_history(history, config,
                          save_path=os.path.join(config.OUTPUTS_DIR, "training_history.png"))

    if not args.skip_tsne:
        plot_tsne_embeddings(model, val_loader, config,
                             save_path=os.path.join(config.OUTPUTS_DIR, "embeddings_tsne.png"))

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
