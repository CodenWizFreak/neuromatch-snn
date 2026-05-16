"""
Visualisation utilities for training curves, embeddings, and retrieval results.
"""

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import os
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE


# ── Training history ──────────────────────────────────────────────────────────

def plot_training_history(history: dict, config, save_path: str = "outputs/training_history.png"):
    """6-panel plot covering loss, distances, separation, violations, LR."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    def _plot(ax, title, ylabel, *series):
        for label, values, style in series:
            ax.plot(epochs, values, style, label=label, linewidth=2)
        ax.set_title(title, fontweight="bold", fontsize=12)
        ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
        ax.legend(); ax.grid(True, alpha=0.3)

    _plot(axes[0, 0], "Triplet Loss", "Loss",
          ("Train", history["train_loss"], "b-"),
          ("Val",   history["val_loss"],   "r-"))

    _plot(axes[0, 1], "Embedding Distances (Train)", "Distance",
          ("Positive", history["train_pos_dist"], "g-"),
          ("Negative", history["train_neg_dist"], "orange"))

    _plot(axes[0, 2], "Distance Separation (Neg − Pos)", "Separation",
          ("Train", history["train_separation"], "b-"),
          ("Val",   history["val_separation"],   "r-"))
    axes[0, 2].axhline(config.MARGIN, color="k", linestyle="--",
                        label=f"Margin ({config.MARGIN})")
    axes[0, 2].legend()

    _plot(axes[1, 0], "Margin Violations", "Violation Rate",
          ("Train", history["train_violations"], "purple"),
          ("Val",   history["val_violations"],   "brown"))

    axes[1, 1].plot(epochs, history["learning_rate"], "teal", linewidth=2)
    axes[1, 1].set_title("Learning Rate Schedule", fontweight="bold", fontsize=12)
    axes[1, 1].set_xlabel("Epoch"); axes[1, 1].set_ylabel("LR")
    axes[1, 1].set_yscale("log"); axes[1, 1].grid(True, alpha=0.3)

    _plot(axes[1, 2], "Embedding Distances (Val)", "Distance",
          ("Positive", history["val_pos_dist"], "g-"),
          ("Negative", history["val_neg_dist"], "orange"))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"✅ Saved: {save_path}")


# ── t-SNE ─────────────────────────────────────────────────────────────────────

def plot_tsne_embeddings(
    model, val_loader, config,
    n_samples: int = 500,
    save_path: str = "outputs/embeddings_tsne.png",
):
    """2-D t-SNE scatter of validation-set embeddings."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.eval()
    emb_list, n = [], 0

    with torch.no_grad():
        for anchor, *_ in val_loader:
            if n >= n_samples:
                break
            anchor = anchor.to(config.DEVICE)
            with torch.amp.autocast("cuda", enabled=config.MIXED_PRECISION):
                emb = model.get_embedding(anchor)
            emb_list.append(emb.cpu().numpy())
            n += len(anchor)

    arr  = np.vstack(emb_list)
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
    pts  = tsne.fit_transform(arr)

    plt.figure(figsize=(12, 10))
    sc = plt.scatter(pts[:, 0], pts[:, 1], c=range(len(pts)), cmap="viridis",
                     alpha=0.6, s=20)
    plt.colorbar(sc, label="Sample Index")
    plt.title("t-SNE: Learned Embedding Space\n(Cross-Modal Siamese Network)",
              fontsize=14, fontweight="bold")
    plt.xlabel("t-SNE Dim 1", fontsize=12)
    plt.ylabel("t-SNE Dim 2", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"✅ Saved: {save_path}")


# ── Retrieval result visualisation ────────────────────────────────────────────

def visualize_top5_retrieval(
    query_patient: str,
    query_scan_slice: np.ndarray,
    query_metadata: dict,
    query_bbox,
    query_center,
    distance_results: list,
    base_path: str,
    modality: str = "flair",
    save_path: str = "outputs/distance_ranked_top5.png",
):
    """2×3 grid: query + top-5 distance-ranked matches with bounding boxes."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    axes = axes.flatten()

    def _draw(ax, scan_slice, bbox, center, title, color):
        ax.imshow(scan_slice.T, cmap="gray", origin="lower")
        if bbox:
            x0, x1, y0, y1 = bbox
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                        fill=False, edgecolor=color, linewidth=2))
            ax.plot(*center, "+", color=color, markersize=15, markeredgewidth=2)
        ax.set_title(title, fontsize=9, fontweight="bold", color=color)
        ax.axis("off")

    _draw(axes[0], query_scan_slice, query_bbox, query_center,
          f"QUERY: {query_patient}\n{query_metadata['hemisphere']} | {query_metadata['lobe']}",
          "dodgerblue")

    for i, res in enumerate(distance_results[:5]):
        try:
            p_dir  = os.path.join(base_path, res["patient_id"])
            scan   = nib.load(os.path.join(p_dir, f"{res['patient_id']}_{modality}.nii")).get_fdata()
            s      = scan[:, :, res["slice_idx"]]
            color  = "orange" if i == 0 else "limegreen"
            title  = (f"Rank {i+1}: {res['patient_id']}\n"
                      f"Sim={res['combined_similarity']:.4f}  Dist={res['center_distance']:.0f}px\n"
                      f"{res['metadata']['hemisphere']} | {res['metadata']['lobe']}")
            _draw(axes[i + 1], s, res["bbox"], res["center"], title, color)
        except Exception as exc:
            axes[i + 1].text(0.5, 0.5, f"Error\n{exc}", ha="center", va="center")
            axes[i + 1].axis("off")

    plt.suptitle(
        f"Distance-Ranked Top-5 — Query: {query_patient} "
        f"({query_metadata['hemisphere']} | {query_metadata['lobe']})",
        fontsize=14, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"✅ Saved: {save_path}")


# ── Summary dashboard ─────────────────────────────────────────────────────────

def plot_retrieval_summary(eval_results: dict, patient_engine, save_path: str = "outputs/retrieval_summary.png"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Score distribution
    all_scores = [s for r in eval_results.get("example_results", []) for s in r["top_scores"]]
    axes[0, 0].hist(all_scores, bins=30, color="steelblue", alpha=0.7, edgecolor="black")
    axes[0, 0].axvline(np.mean(all_scores), color="red", linestyle="--",
                        label=f"Mean: {np.mean(all_scores):.3f}")
    axes[0, 0].set_title("Similarity Score Distribution", fontweight="bold")
    axes[0, 0].set_xlabel("Score"); axes[0, 0].set_ylabel("Count")
    axes[0, 0].legend(); axes[0, 0].grid(True, alpha=0.3)

    # Score vs rank
    ranks = list(range(1, 11))
    mean_by_rank = []
    for ri in range(10):
        vals = [r["top_scores"][ri] for r in eval_results.get("example_results", [])
                if len(r["top_scores"]) > ri]
        mean_by_rank.append(np.mean(vals) if vals else 0)
    axes[0, 1].plot(ranks, mean_by_rank, "o-", linewidth=2, color="coral")
    axes[0, 1].set_title("Mean Similarity vs Rank", fontweight="bold")
    axes[0, 1].set_xlabel("Rank"); axes[0, 1].set_ylabel("Mean Score")
    axes[0, 1].grid(True, alpha=0.3)

    # Diversity bar
    axes[1, 0].bar(["Diversity@10"], [eval_results["diversity"]], color="green", alpha=0.7)
    axes[1, 0].set_ylim(0, 1.0)
    axes[1, 0].axhline(1.0, color="red", linestyle="--")
    axes[1, 0].text(0, eval_results["diversity"] + 0.03,
                    f"{eval_results['diversity']:.3f}", ha="center", fontsize=12, fontweight="bold")
    axes[1, 0].set_title("Patient Diversity in Top-10", fontweight="bold")
    axes[1, 0].grid(True, alpha=0.3, axis="y")

    # Text summary
    summary = (
        f"PATIENT-LEVEL RETRIEVAL SUMMARY\n\n"
        f"Queries   : {eval_results['num_queries']}\n"
        f"Database  : {len(patient_engine.patient_embeddings)} patients\n\n"
        f"Diversity@10 : {eval_results['diversity']:.3f}\n"
        f"Mean score   : {eval_results['mean_score']:.3f}\n"
        f"Score std    : {eval_results['std_score']:.3f}\n"
        f"Consistency  : {eval_results['consistency']:.3f}\n"
    )
    axes[1, 1].text(0.1, 0.5, summary, fontsize=11, family="monospace",
                    va="center", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
    axes[1, 1].axis("off")

    plt.suptitle("Patient-Level Retrieval Performance", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"✅ Saved: {save_path}")
