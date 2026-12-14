import json, time, requests
from src.extraction.schema import StructuredOffer

PROMPTS = {
    "v1": "Extract IT job requirements into ONE JSON object with keys: role_summary (2-3 sentences, duties only), role_category (software_engineering|devops_infrastructure|data_ai|cybersecurity|qa_testing|design_ux|product_operations|sales_marketing|support|other), mandatory_skills (lowercase list), nice_to_have_skills (lowercase list), min_years_experience (int or null), soft_skills (list). JSON only.",
    "v2": "Extract ONLY factual IT job requirements into ONE JSON object. Ignore company marketing, benefits, and legal footers. Keys: role_summary (2-3 concise sentences: duties, domain, stack), role_category (software_engineering|devops_infrastructure|data_ai|cybersecurity|qa_testing|design_ux|product_operations|sales_marketing|support|other; use sales_marketing for sales/pre-sales/marketing roles), mandatory_skills (required lowercase canonical tech names; no soft skills; never invent), nice_to_have_skills (bonus tech or []), min_years_experience (min required integer years or null, never 0), soft_skills (max 6 short items or []). Return ONLY valid JSON.",
}

def extract_offer_llm(offer, model, prompt_version="v2", cfg=None):
    cfg = cfg or {}
    msgs = [
        {"role": "system", "content": PROMPTS[prompt_version]},
        {"role": "user", "content": f"Job title: {offer['title']}\n\n{offer['clean_text'][:cfg.get('max_input_chars', 9500)]}"},
    ]
    t0, err, retries = time.perf_counter(), None, cfg.get("max_retries", 2)
    for attempt in range(retries + 1):
        try:
            r = requests.post(
                cfg.get("ollama_url", "http://localhost:11434/api/chat"),
                json={"model": model, "messages": msgs, "format": "json", "stream": False,
                      "options": {"temperature": cfg.get("temperature", 0.0), "num_ctx": cfg.get("num_ctx", 4096)}},
                timeout=180,
            )
            r.raise_for_status()
            raw = r.json()["message"]["content"]
            parsed = StructuredOffer.model_validate(json.loads(raw[raw.find("{"):raw.rfind("}") + 1]))
            return {"ok": True, "data": parsed.model_dump(), "retries": attempt, "elapsed_s": round(time.perf_counter() - t0, 3), "error": None}
        except Exception as e:
            err = str(e)[:200]
            msgs.append({"role": "user", "content": f"Fix JSON error: {err}. Return ONLY valid JSON."})
    return {"ok": False, "data": None, "retries": retries, "elapsed_s": round(time.perf_counter() - t0, 3), "error": err}
