import json, sys, time, yaml
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.extraction.llm_extractor import extract_offer_llm

cfg = yaml.safe_load((ROOT / "config/config.yaml").read_text(encoding="utf-8"))
offers = json.loads((ROOT / cfg["paths"]["clean_offers"]).read_text(encoding="utf-8"))
sr, out = cfg["structured_rag"], ROOT / cfg["paths"]["processed_offers"]
out.parent.mkdir(parents=True, exist_ok=True)
done = {r["id"]: r for r in json.loads(out.read_text(encoding="utf-8"))} if out.exists() else {}
t0 = time.perf_counter()

for i, o in enumerate(offers, 1):
    if done.get(o["id"], {}).get("ok"): continue
    res = extract_offer_llm(o, sr["llm_model"], sr["prompt_version"], sr)
    done[o["id"]] = {"id": o["id"], "title": o["title"], "company": o.get("company") or o.get("companyName", ""), "industry": o.get("industry", ""), **res}
    print(f"[{i}/{len(offers)}] ok={res['ok']} r={res['retries']} {res['elapsed_s']}s | {o['title'][:50]}", flush=True)
    if i % 5 == 0 or i == len(offers):
        out.write_text(json.dumps(list(done.values()), indent=2, ensure_ascii=False), encoding="utf-8")

recs = list(done.values())
out.write_text(json.dumps(recs, indent=2, ensure_ascii=False), encoding="utf-8")
ok = sum(r["ok"] for r in recs)
first = sum(r["ok"] and r["retries"] == 0 for r in recs)
stats = {"model": sr["llm_model"], "prompt": sr["prompt_version"], "total": len(recs), "json_ok": ok,
         "json_ok_pct": round(100 * ok / len(recs), 2), "first_try_pct": round(100 * first / len(recs), 2),
         "retries": sum(r["retries"] for r in recs), "avg_s": round(sum(r["elapsed_s"] for r in recs) / len(recs), 2),
         "total_min": round((time.perf_counter() - t0) / 60, 2)}
(ROOT / "data/processed/extraction_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
print("STATS:", stats, flush=True)
