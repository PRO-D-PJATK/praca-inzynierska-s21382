import csv, json, sys
from pathlib import Path
sys.path.insert(0, ".")
from src.evaluation.metrics import ndcg_at_k, mrr_score, wilcoxon_p

qrels = {}
for fn in ("blind_eval.csv", "blind_eval_new.csv"):
    for r in csv.DictReader(open(f"data/evaluation/{fn}", encoding="utf-8-sig")):
        if (r.get("relevance") or "").strip():
            qrels.setdefault(r["query_id"], {})[str(r["offer_id"])] = int(r["relevance"])

queries = json.loads(Path("data/evaluation/queries_test.json").read_text(encoding="utf-8"))
base = json.loads(Path("data/evaluation/baseline_rankings.json").read_text(encoding="utf-8"))
srag = json.loads(Path("data/evaluation/structured_rag_rankings.json").read_text(encoding="utf-8"))
systems = {"bm25": base["bm25"], "naive_rag": base["naive_rag"], "structured_rag": srag}

ndcg, mrr = {s: [] for s in systems}, {s: [] for s in systems}
for q in queries:
    pool = list(qrels[q["id"]].values())
    for s, rank in systems.items():
        ids = [str(x.get("offer_id", x.get("id")) if isinstance(x, dict) else x) for x in rank[q["id"]][:5]]
        rels = [qrels[q["id"]].get(i, 0) for i in ids]
        ndcg[s].append(ndcg_at_k(rels, pool, 5))
        mrr[s].append(mrr_score(rels, 5))

for s in systems:
    print(f"{s:15s} | NDCG@5={sum(ndcg[s])/len(queries):.4f} | MRR@5={sum(mrr[s])/len(queries):.4f}")

p = {
    "srag_vs_bm25_ndcg": round(wilcoxon_p(ndcg["structured_rag"], ndcg["bm25"]), 4),
    "srag_vs_naive_ndcg": round(wilcoxon_p(ndcg["structured_rag"], ndcg["naive_rag"]), 4),
    "srag_vs_bm25_mrr": round(wilcoxon_p(mrr["structured_rag"], mrr["bm25"]), 4),
    "srag_vs_naive_mrr": round(wilcoxon_p(mrr["structured_rag"], mrr["naive_rag"]), 4),
}
print("Wilcoxon p:", p)
Path("data/evaluation/final_eval_results.json").write_text(json.dumps({"ndcg": ndcg, "mrr": mrr, "wilcoxon_p": p}, indent=2), encoding="utf-8")
