"""
Training and validation loops for the Siamese Network.

Uses:
  - AdamW optimiser
  - Cosine annealing LR schedule
  - Automatic Mixed Precision (AMP)
  - Early stopping on validation loss
  - Gradient clipping
"""

import gc
import os
import time

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm


# ── Single-epoch helpers ─────────────────────────────────────────────────────

def train_epoch(model, dataloader, optimizer, scaler, config, epoch: int) -> dict:
    model.train()
    totals = dict(loss=0, pos_dist=0, neg_dist=0, violations=0, separation=0)

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for anchor, positive, negative, _ in pbar:
        anchor   = anchor.to(config.DEVICE, non_blocking=True)
        positive = positive.to(config.DEVICE, non_blocking=True)
        negative = negative.to(config.DEVICE, non_blocking=True)

        optimizer.zero_grad()

        with torch.amp.autocast("cuda", enabled=config.MIXED_PRECISION):
            _, loss, metrics = model(anchor, positive, negative)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)
        scaler.step(optimizer)
        scaler.update()

        totals["loss"]       += loss.item()
        totals["pos_dist"]   += metrics["pos_dist"]
        totals["neg_dist"]   += metrics["neg_dist"]
        totals["violations"] += metrics["margin_violations"]
        totals["separation"] += metrics["mean_separation"]

        pbar.set_postfix(
            loss=f"{loss.item():.4f}",
            sep=f"{metrics['mean_separation']:.3f}",
        )

    n = len(dataloader)
    return {k: v / n for k, v in totals.items()}


def validate_epoch(model, dataloader, config) -> dict:
    model.eval()
    totals = dict(loss=0, pos_dist=0, neg_dist=0, violations=0, separation=0)

    with torch.no_grad():
        for anchor, positive, negative, _ in tqdm(dataloader, desc="Val", leave=False):
            anchor   = anchor.to(config.DEVICE, non_blocking=True)
            positive = positive.to(config.DEVICE, non_blocking=True)
            negative = negative.to(config.DEVICE, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=config.MIXED_PRECISION):
                _, loss, metrics = model(anchor, positive, negative)

            totals["loss"]       += loss.item()
            totals["pos_dist"]   += metrics["pos_dist"]
            totals["neg_dist"]   += metrics["neg_dist"]
            totals["violations"] += metrics["margin_violations"]
            totals["separation"] += metrics["mean_separation"]

    n = len(dataloader)
    return {k: v / n for k, v in totals.items()}


# ── Full training run ─────────────────────────────────────────────────────────

def train(model, train_loader, val_loader, config) -> dict:
    """
    Train the Siamese network and return the training history dict.

    Checkpoints are saved under ``config.CHECKPOINT_DIR``.
    """
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
        betas=(0.9, 0.999),
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=config.NUM_EPOCHS, eta_min=1e-6)
    scaler    = torch.amp.GradScaler("cuda", enabled=config.MIXED_PRECISION)

    history = {k: [] for k in [
        "train_loss", "val_loss",
        "train_pos_dist", "train_neg_dist",
        "val_pos_dist",   "val_neg_dist",
        "train_violations", "val_violations",
        "train_separation", "val_separation",
        "learning_rate",
    ]}

    best_val_loss   = float("inf")
    best_separation = -float("inf")
    patience_count  = 0
    start_time      = time.time()

    for epoch in range(1, config.NUM_EPOCHS + 1):
        t0 = time.time()

        train_m = train_epoch(model, train_loader, optimizer, scaler, config, epoch)
        val_m   = validate_epoch(model, val_loader, config)
        scheduler.step()
        lr = optimizer.param_groups[0]["lr"]

        # Record history
        history["train_loss"].append(train_m["loss"])
        history["val_loss"].append(val_m["loss"])
        history["train_pos_dist"].append(train_m["pos_dist"])
        history["train_neg_dist"].append(train_m["neg_dist"])
        history["val_pos_dist"].append(val_m["pos_dist"])
        history["val_neg_dist"].append(val_m["neg_dist"])
        history["train_violations"].append(train_m["violations"])
        history["val_violations"].append(val_m["violations"])
        history["train_separation"].append(train_m["separation"])
        history["val_separation"].append(val_m["separation"])
        history["learning_rate"].append(lr)

        epoch_time = time.time() - t0
        print(
            f"\nEpoch {epoch}/{config.NUM_EPOCHS}  ({epoch_time:.1f}s)  LR={lr:.6f}\n"
            f"  Train loss={train_m['loss']:.4f}  sep={train_m['separation']:.3f}"
            f"  pos/neg={train_m['pos_dist']:.3f}/{train_m['neg_dist']:.3f}\n"
            f"  Val   loss={val_m['loss']:.4f}  sep={val_m['separation']:.3f}"
            f"  pos/neg={val_m['pos_dist']:.3f}/{val_m['neg_dist']:.3f}\n"
            f"  Violations: train={train_m['violations']:.2%}  val={val_m['violations']:.2%}"
        )

        # Best-loss checkpoint
        if val_m["loss"] < best_val_loss - 0.001:
            best_val_loss  = val_m["loss"]
            patience_count = 0
            _save(model, optimizer, epoch, val_m, history,
                  os.path.join(config.CHECKPOINT_DIR, "best_model_loss.pth"))
            print(f"  ✓ Best loss checkpoint saved  ({best_val_loss:.4f})")
        else:
            patience_count += 1
            print(f"  ⚠ No loss improvement ({patience_count}/{config.EARLY_STOP_PATIENCE})")

        # Best-separation checkpoint
        if val_m["separation"] > best_separation:
            best_separation = val_m["separation"]
            _save(model, optimizer, epoch, val_m, history,
                  os.path.join(config.CHECKPOINT_DIR, "best_model_separation.pth"))
            print(f"  ✓ Best separation checkpoint saved  ({best_separation:.3f})")

        # Periodic checkpoint
        if epoch % 5 == 0:
            _save(model, optimizer, epoch, val_m, history,
                  os.path.join(config.CHECKPOINT_DIR, f"checkpoint_epoch_{epoch}.pth"))
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Early stopping
        if patience_count >= config.EARLY_STOP_PATIENCE:
            print(f"\n🛑 Early stopping at epoch {epoch}.")
            break

    total_time = time.time() - start_time
    print(f"\n✅ Training complete in {total_time / 60:.1f} min")
    print(f"   Best val loss      : {best_val_loss:.4f}")
    print(f"   Best val separation: {best_separation:.3f}")

    return history


# ── Utility ──────────────────────────────────────────────────────────────────

def _save(model, optimizer, epoch, metrics, history, path: str) -> None:
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
        "history": history,
    }, path)
