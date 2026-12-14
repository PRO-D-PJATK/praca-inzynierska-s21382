import csv, json, sys, time
from pathlib import Path
sys.path.insert(0, ".")
from src.retrieval.structured_rag import StructuredRAG

recs = json.loads(Path("data/processed/structured_offers.json").read_text(encoding="utf-8"))
clean = {str(o["id"]): o for o in json.loads(Path("data/interim/clean_offers.json").read_text(encoding="utf-8"))}
queries = json.loads(Path("data/evaluation/queries_test.json").read_text(encoding="utf-8"))

t0 = time.perf_counter()
rag = StructuredRAG(recs)
index_s = round(time.perf_counter() - t0, 2)

t1 = time.perf_counter()
rankings = {q["id"]: rag.search(q["text"]) for q in queries}
q_ms = round(1000 * (time.perf_counter() - t1) / len(queries), 1)
Path("data/evaluation/structured_rag_rankings.json").write_text(json.dumps(rankings, indent=2), encoding="utf-8")

rated = {(r["query_id"], str(r["offer_id"])) for r in csv.DictReader(open("data/evaluation/blind_eval.csv", encoding="utf-8-sig")) if (r.get("relevance") or "").strip()}
n = 0
with open("data/evaluation/blind_eval_new.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["query_id", "query_type", "query", "offer_id", "title", "company", "level", "industry", "snippet", "relevance"])
    for q in queries:
        for h in rankings[q["id"]][:5]:
            if (q["id"], str(h["offer_id"])) not in rated:
                o = clean[str(h["offer_id"])]
                w.writerow([q["id"], q["type"], q["text"], h["offer_id"], h["title"], o.get("company", ""), o.get("level", ""), o.get("industry", ""), " ".join(o["clean_text"].split())[:350], ""])
                n += 1

print(f"Index: {index_s}s | Query: {q_ms}ms | New pairs: {n}/100")
print("Eval files:", [p.name for p in sorted(Path("data/evaluation").glob("*"))])
