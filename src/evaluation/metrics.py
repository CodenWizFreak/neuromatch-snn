"""
Quantitative evaluation for the patient-level retrieval system.

Metrics implemented
-------------------
  Recall@K          – fraction of relevant patients found in top-K
  Precision@K       – fraction of top-K that are relevant
  mAP               – mean average precision
  Patient Diversity – uniqueness of top-K results
  Consistency       – inter-query Jaccard similarity

Ground truth
------------
Because clinical relevance labels are unavailable, pseudo-ground-truth
is derived from embedding cosine similarity:
  - Validation-set patient centroids are compared pairwise.
  - A threshold (default 0.85) determines which pairs are "relevant".
"""

import random

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


# ── Ground-truth creation ─────────────────────────────────────────────────────

def create_pseudo_ground_truth(patient_engine, similarity_threshold: float = 0.85) -> tuple:
    """
    Build a relevance dictionary from validation-set embedding centroids.

    Returns
    -------
    relevance_dict : {patient_id: set_of_relevant_patient_ids}
    sim_matrix     : (N, N) pairwise cosine-similarity matrix
    """
    centroids = {}
    for pid, emb_list in patient_engine.patient_embeddings.items():
        c = torch.stack(emb_list).mean(0)
        centroids[pid] = F.normalize(c, p=2, dim=0)

    pids = list(centroids.keys())
    N    = len(pids)
    sim  = np.zeros((N, N))
    for i, a in enumerate(pids):
        for j, b in enumerate(pids):
            sim[i, j] = torch.dot(centroids[a], centroids[b]).item() if i != j else 1.0

    relevance = {}
    for i, pid in enumerate(pids):
        top5 = np.argsort(sim[i])[::-1][:5]
        relevance[pid] = {pids[j] for j in top5 if sim[i, j] > similarity_threshold}

    avg_rel = np.mean([len(v) for v in relevance.values()])
    print(f"✅ Pseudo ground truth: {N} patients, threshold={similarity_threshold}, "
          f"avg relevant={avg_rel:.1f}")
    return relevance, sim


# ── Retrieval metrics ────────────────────────────────────────────────────────

def evaluate_retrieval_metrics(
    patient_engine,
    test_loader,
    config,
    ground_truth: dict,
    k_values: list | None = None,
    max_queries: int = 100,
) -> dict:
    """
    Compute Recall@K, Precision@K, and mAP on the test split.

    Parameters
    ----------
    ground_truth : output of ``create_pseudo_ground_truth``
    """
    k_values = k_values or config.TOP_K_VALUES

    all_recalls    = {k: [] for k in k_values}
    all_precisions = {k: [] for k in k_values}
    all_aps: list  = []
    num_queries    = 0

    with torch.no_grad():
        for images, _, _, patients in tqdm(test_loader, desc="Eval"):
            if num_queries >= max_queries:
                break
            for i in range(images.shape[0]):
                if num_queries >= max_queries:
                    break

                query_img    = images[i : i + 1]
                query_patient = patients[i]

                top_patients, _, _ = patient_engine.query_similar_patients(
                    query_img, top_k=max(k_values), aggregation="mean",
                    use_embeddings=True, config=config
                )

                relevant = _get_relevant(
                    query_patient, query_img, patient_engine, ground_truth, config
                )

                for k in k_values:
                    tp = len(set(top_patients[:k]) & relevant)
                    all_recalls[k].append(tp / len(relevant) if relevant else 0)
                    all_precisions[k].append(tp / k)

                # AP
                ap, nr = 0.0, 0
                for rank, pid in enumerate(top_patients, 1):
                    if pid in relevant:
                        nr += 1
                        ap += nr / rank
                all_aps.append(ap / max(len(relevant), 1))
                num_queries += 1

    print(f"\n{'='*70}\nRETRIEVAL METRICS  (n={num_queries} queries)\n{'='*70}")
    for k in k_values:
        print(f"  Recall@{k:<3}: {np.mean(all_recalls[k]):.4f}")
        print(f"  Precision@{k:<3}: {np.mean(all_precisions[k]):.4f}")
    print(f"\n  mAP : {np.mean(all_aps):.4f}")
    print("="*70)

    return {
        "recalls":    {k: float(np.mean(all_recalls[k]))    for k in k_values},
        "precisions": {k: float(np.mean(all_precisions[k])) for k in k_values},
        "mAP":        float(np.mean(all_aps)),
    }


def evaluate_unsupervised(
    patient_engine,
    test_loader,
    config,
    max_queries: int = 100,
) -> dict:
    """
    Compute model-quality metrics that do NOT require clinical labels:
      • Patient Diversity@10
      • Score distribution statistics
      • Inter-query Consistency (Jaccard)
    """
    query_results:      list = []
    patient_to_results: dict = {}
    all_scores:         list = []
    num_queries = 0

    with torch.no_grad():
        for images, _, _, patients in tqdm(test_loader, desc="Unsupervised eval"):
            if num_queries >= max_queries:
                break
            for i in range(images.shape[0]):
                if num_queries >= max_queries:
                    break
                q_img = images[i : i + 1]
                q_pid = patients[i]

                top_patients, top_scores, _ = patient_engine.query_similar_patients(
                    q_img, top_k=10, aggregation="mean",
                    use_embeddings=True, config=config
                )
                query_results.append({"query_patient": q_pid,
                                       "top_patients": top_patients,
                                       "top_scores": top_scores})
                all_scores.extend(top_scores)
                patient_to_results.setdefault(q_pid, []).append(top_patients)
                num_queries += 1

    diversity = np.mean([
        len(set(r["top_patients"])) / len(r["top_patients"])
        for r in query_results
    ])

    consistency_scores = []
    for result_lists in patient_to_results.values():
        if len(result_lists) >= 2:
            for a in range(len(result_lists)):
                for b in range(a + 1, len(result_lists)):
                    s1, s2 = set(result_lists[a]), set(result_lists[b])
                    consistency_scores.append(len(s1 & s2) / len(s1 | s2))
    consistency = float(np.mean(consistency_scores)) if consistency_scores else 0.0

    print(f"\n{'='*70}\nUNSUPERVISED QUALITY METRICS  (n={num_queries})\n{'='*70}")
    print(f"  Diversity@10 : {diversity:.4f}  ({'✅' if diversity >= 0.95 else '⚠'})")
    print(f"  Mean score   : {np.mean(all_scores):.4f}")
    print(f"  Score std    : {np.std(all_scores):.4f}")
    print(f"  Consistency  : {consistency:.4f}")
    print("="*70)

    return {
        "num_queries":  num_queries,
        "diversity":    float(diversity),
        "mean_score":   float(np.mean(all_scores)),
        "std_score":    float(np.std(all_scores)),
        "consistency":  consistency,
        "example_results": query_results[:5],
    }


def random_baseline_comparison(
    patient_engine, test_loader, config, ground_truth: dict,
    num_queries: int = 100
) -> dict:
    """Compare model Precision@K against a random selection baseline."""
    all_patient_ids = list(patient_engine.patient_embeddings.keys())

    prec: dict = {
        "model_k5": [], "random_k5": [],
        "model_k10": [], "random_k10": [],
    }
    count = 0

    with torch.no_grad():
        for images, _, _, patients in test_loader:
            if count >= num_queries:
                break
            for i in range(images.shape[0]):
                if count >= num_queries:
                    break
                q_img = images[i : i + 1].to(config.DEVICE)
                q_pid = patients[i]

                top_model, _, _ = patient_engine.query_similar_patients(
                    q_img, top_k=10, use_embeddings=True, config=config
                )
                top_random = random.sample(all_patient_ids, min(10, len(all_patient_ids)))
                relevant   = _get_relevant(q_pid, q_img, patient_engine, ground_truth, config)

                for k, mk, rk in [(5, "model_k5", "random_k5"), (10, "model_k10", "random_k10")]:
                    prec[mk].append(len(set(top_model[:k]) & relevant) / k)
                    prec[rk].append(len(set(top_random[:k]) & relevant) / k)
                count += 1

    print(f"\n{'='*70}\nRANDOM BASELINE COMPARISON  (n={count})\n{'='*70}")
    for suffix in ("k5", "k10"):
        label = suffix.replace("k", "K=")
        m = np.mean(prec[f"model_{suffix}"])
        r = np.mean(prec[f"random_{suffix}"])
        imp = (m - r) / max(r, 1e-6) * 100
        print(f"  Precision@{label}: model={m:.3f}  random={r:.3f}  ({imp:+.1f}%)")
    print("="*70)

    return {k: float(np.mean(v)) for k, v in prec.items()}


# ── Internal helper ───────────────────────────────────────────────────────────

def _get_relevant(
    query_patient: str,
    query_img: torch.Tensor,
    patient_engine,
    ground_truth: dict,
    config,
) -> set:
    """Return the set of relevant patients for a query (from GT or adaptive threshold)."""
    if query_patient in ground_truth:
        return ground_truth[query_patient]

    # Adaptive: top-3 validation patients with sim > threshold
    with torch.no_grad():
        q_emb = patient_engine.siamese_model.get_embedding(
            query_img.to(config.DEVICE)
        ).squeeze(0)
        q_norm = F.normalize(q_emb, p=2, dim=0)

    sims = []
    for pid, emb_list in patient_engine.patient_embeddings.items():
        max_sim = max(
            torch.dot(q_norm, F.normalize(e.to(config.DEVICE), p=2, dim=0)).item()
            for e in emb_list
        )
        sims.append((pid, max_sim))

    sims.sort(key=lambda x: x[1], reverse=True)
    gt = config.GT_SIMILARITY_THRESHOLD
    relevant = {p for p, s in sims[:3] if s > gt}
    return relevant if relevant else {sims[0][0]}
