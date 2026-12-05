"""FAISS indexing and retrieval metrics."""
import time

import faiss
import numpy as np


def build_index(emb: np.ndarray) -> faiss.Index:
    """Exact inner-product index; embeddings are L2-normalised so IP == cosine."""
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(np.ascontiguousarray(emb, dtype=np.float32))
    return index


def _recall_at(hits_rank: np.ndarray, ks):
    # hits_rank: 0-based rank of first relevant item, or large value if not in top-k
    return {f"R@{k}": float((hits_rank < k).mean() * 100) for k in ks}


def text_to_image(img_emb, txt_emb, cap2img, ks=(1, 5, 10)):
    index = build_index(img_emb)
    t0 = time.perf_counter()
    _, idx = index.search(np.ascontiguousarray(txt_emb, dtype=np.float32), max(ks))
    search_ms = (time.perf_counter() - t0) / len(txt_emb) * 1000
    gt = np.asarray(cap2img)[:, None]
    match = idx == gt
    rank = np.where(match.any(1), match.argmax(1), 10**9)
    out = _recall_at(rank, ks)
    out["MRR@10"] = float(np.where(rank < max(ks), 1.0 / (rank + 1), 0).mean() * 100)
    out["search_ms_per_query"] = search_ms
    return out


def image_to_text(img_emb, txt_emb, cap2img, ks=(1, 5, 10)):
    index = build_index(txt_emb)
    _, idx = index.search(np.ascontiguousarray(img_emb, dtype=np.float32), max(ks))
    cap2img = np.asarray(cap2img)
    match = cap2img[idx] == np.arange(len(img_emb))[:, None]
    rank = np.where(match.any(1), match.argmax(1), 10**9)
    return _recall_at(rank, ks)


def image_to_image(img_emb, labels, ks=(1, 10)):
    """Query-by-example on a labelled set: same class == relevant, query excluded.

    Reports Precision@k and mAP@R (Musgrave et al., 2020), where R is the number
    of relevant items for the query.
    """
    labels = np.asarray(labels)
    counts = np.bincount(labels)
    R = counts[labels] - 1                      # relevant items per query (minus itself)
    k_max = int(max(R.max(), max(ks)))
    index = build_index(img_emb)
    _, idx = index.search(np.ascontiguousarray(img_emb, dtype=np.float32), k_max + 1)

    # drop the query itself (normally rank 0, but be robust to duplicates)
    q = np.arange(len(img_emb))[:, None]
    keep = idx != q
    idx = np.stack([row[m][:k_max] for row, m in zip(idx, keep)])
    rel = labels[idx] == labels[:, None]

    out = {f"P@{k}": float(rel[:, :k].mean() * 100) for k in ks}
    aps = []
    for r_row, r in zip(rel, R):
        r_row = r_row[:r]
        prec = np.cumsum(r_row) / np.arange(1, r + 1)
        aps.append((prec * r_row).sum() / r)
    out["mAP@R"] = float(np.mean(aps) * 100)
    return out
