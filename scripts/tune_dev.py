import json, sys, yaml
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.extraction.llm_extractor import extract_offer_llm
from src.extraction.rule_parser import parse_offer

cfg = yaml.safe_load((ROOT / "config/config.yaml").read_text(encoding="utf-8"))
offers = {o["id"]: o for o in json.loads((ROOT / cfg["paths"]["clean_offers"]).read_text(encoding="utf-8"))}
dev = [offers[i] for i in json.loads((ROOT / cfg["paths"]["splits"]).read_text(encoding="utf-8"))["dev_ids"]]
sr = cfg["structured_rag"]

summary, details = [], {}
for model in ["qwen2.5-coder:7b", "mistral-nemo:12b", "qwen2.5-coder:14b"]:
    for pv in ["v1", "v2"]:
        recs, times, cov, yrs, n_sk = [], [], [], [], []
        ok = first_ok = retries = 0
        for o in dev:
            res, rp = extract_offer_llm(o, model, pv, sr), parse_offer(o["clean_text"])
            times.append(res["elapsed_s"]); retries += res["retries"]
            if res["ok"]:
                ok += 1; first_ok += int(res["retries"] == 0)
                sk = set(res["data"]["mandatory_skills"]) | set(res["data"]["nice_to_have_skills"])
                n_sk.append(len(sk))
                if rp["skills"]: cov.append(len(sk & set(rp["skills"])) / len(rp["skills"]))
                yrs.append(int(res["data"]["min_years_experience"] == rp["min_years_experience"]))
            recs.append({"id": o["id"], "title": o["title"], "industry": o["industry"], "rule_parser": rp, "llm": res})
        details[f"{model}__{pv}"] = recs
        avg_t = sum(times) / len(times)
        row = {"model": model, "prompt": pv, "json_ok_pct": round(100 * ok / len(dev), 1), "first_try_pct": round(100 * first_ok / len(dev), 1),
               "retries": retries, "avg_s": round(avg_t, 2), "est_394_min": round(avg_t * 394 / 60, 1),
               "avg_skills": round(sum(n_sk) / max(len(n_sk), 1), 1), "rp_recall": round(sum(cov) / max(len(cov), 1), 3),
               "yrs_match": round(sum(yrs) / max(len(yrs), 1), 3)}
        summary.append(row); print(row)

(ROOT / "data/evaluation/dev_tuning_results.json").write_text(json.dumps({"summary": summary, "details": details}, indent=2), encoding="utf-8")
