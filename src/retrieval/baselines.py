import re, time
from pathlib import Path
import numpy as np, torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

def run_bm25(offers, queries, top_k, k1=1.5, b=0.75, lowercase=True):
    tok = lambda s: re.findall(r"[a-zA-Z0-9+#.-]+", s.lower() if lowercase else s)
    t0 = time.perf_counter()
    bm25 = BM25Okapi([tok(f"{o['title']} {o['clean_text']}") for o in offers], k1=k1, b=b)
    idx_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    res = {}
    for q in queries:
        sc = bm25.get_scores(tok(q["text"]))
        idx = np.argsort(sc)[::-1][:top_k]
        res[q["id"]] = [{"id": offers[i]["id"], "score": round(float(sc[i]), 4)} for i in idx]
    return res, round(idx_s, 3), round((time.perf_counter() - t0) / len(queries) * 1000, 2)

def chunk(text, size_tok=500, overlap_tok=50):
    w = text.split()
    sz = max(1, int(size_tok / 1.33))
    step = max(1, sz - int(overlap_tok / 1.33))
    return [" ".join(w[i:i + sz]) for i in range(0, len(w), step)] or [text]

def run_naive_rag(offers, queries, top_k, model_name, chunk_size_tokens=500, chunk_overlap_tokens=50, normalize_l2=True, cache_path=None):
    model = SentenceTransformer(model_name, device="cuda" if torch.cuda.is_available() else "cpu", token=False)
    cache = Path(cache_path) if cache_path else None
    t0 = time.perf_counter()
    if cache and cache.exists():
        d = np.load(cache, allow_pickle=True)
        embs, c_ids = d["embs"], d["c_ids"].tolist()
    else:
        texts, c_ids = [], []
        for o in offers:
            for ch in chunk(f"{o['title']} {o['clean_text']}", chunk_size_tokens, chunk_overlap_tokens):
                texts.append(ch); c_ids.append(o["id"])
        embs = model.encode(texts, batch_size=16, normalize_embeddings=normalize_l2, show_progress_bar=True).astype(np.float32)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, embs=embs, c_ids=np.array(c_ids, dtype=object))
    idx_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    q_embs = model.encode([q["text"] for q in queries], normalize_embeddings=normalize_l2).astype(np.float32)
    res = {}
    for q, qv in zip(queries, q_embs):
        best = {}
        for oid, s in zip(c_ids, embs @ qv):
            if oid not in best or s > best[oid]:
                best[oid] = float(s)
        res[q["id"]] = [{"id": k, "score": round(v, 4)} for k, v in sorted(best.items(), key=lambda x: -x[1])[:top_k]]
    return res, round(idx_s, 3), round((time.perf_counter() - t0) / len(queries) * 1000, 2), len(c_ids)
