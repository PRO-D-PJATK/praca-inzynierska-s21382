import csv, json, random, sys
from pathlib import Path
import numpy as np, torch, yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.retrieval.baselines import run_bm25, run_naive_rag
from src.extraction.rule_parser import parse_offer

cfg_path = sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] == "--config" else "config/config.yaml"
cfg = yaml.safe_load((ROOT / cfg_path).read_text(encoding="utf-8"))
random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])

offers = json.loads((ROOT / cfg["paths"]["clean_offers"]).read_text(encoding="utf-8"))
by_id = {o["id"]: o for o in offers}
queries = json.loads((ROOT / cfg["paths"]["queries_test"]).read_text(encoding="utf-8"))
splits = json.loads((ROOT / cfg["paths"]["splits"]).read_text(encoding="utf-8"))
k = cfg["evaluation"]["aux_top_k"]

bm25_res, bm25_idx, bm25_q = run_bm25(offers, queries, k, **cfg["bm25"])
csz = cfg["naive_rag"]["chunk_size_tokens"]
rag_res, rag_idx, rag_q, n_chunks = run_naive_rag(
    offers, queries, k, cfg["embeddings"]["model_name"],
    normalize_l2=cfg["embeddings"]["normalize_l2"],
    cache_path=ROOT / cfg["paths"]["models_dir"] / f"naive_rag_c{csz}.npz",
    **cfg["naive_rag"],
)

edir = ROOT / "data/evaluation"
timings = {"bm25_idx_s": bm25_idx, "bm25_q_ms": bm25_q, "rag_idx_s": rag_idx, "rag_q_ms": rag_q, "rag_chunks": n_chunks}
(edir / "baseline_rankings.json").write_text(json.dumps({"timings": timings, "bm25": bm25_res, "naive_rag": rag_res}, indent=2), encoding="utf-8")

rng, rows = random.Random(cfg["seed"]), []
for q in queries:
    pool = sorted({r["id"] for r in bm25_res[q["id"]] + rag_res[q["id"]]})
    rng.shuffle(pool)
    for oid in pool:
        o = by_id[oid]
        rows.append([q["id"], q["type"], q["text"], oid, o["title"], o["company"], o["level"], o["industry"], o["clean_text"][:350], ""])

bcsv = edir / "blind_eval.csv"
if not bcsv.exists():
    with open(bcsv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "query_type", "query", "offer_id", "title", "company", "level", "industry", "snippet", "relevance"])
        w.writerows(rows)

preds = {oid: parse_offer(by_id[oid]["clean_text"]) for oid in splits["holdout_ids"]}
(edir / "rule_parser_holdout.json").write_text(json.dumps(preds, indent=2), encoding="utf-8")

gold = edir / "holdout_gold.json"
if not gold.exists():
    tpl = {oid: {"title": by_id[oid]["title"], "company": by_id[oid]["company"], "skills": [], "min_years_experience": None} for oid in splits["holdout_ids"]}
    gold.write_text(json.dumps(tpl, indent=2), encoding="utf-8")

print(json.dumps(timings))
print(f"blind_pairs={len(rows)}, holdout_parsed={len(preds)}")
