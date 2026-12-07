import html, json, random, re
from collections import Counter
from pathlib import Path
from bs4 import BeautifulSoup


def clean_html(text):
    raw = BeautifulSoup(html.unescape(text or ""), "html.parser").get_text(" ")
    return re.sub(r"\s+", " ", raw).strip()


def save_json(path, data):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def preprocess_offers(raw_path, out_path):
    jobs = json.loads(Path(raw_path).read_text(encoding="utf-8"))
    cleaned = []
    for j in jobs:
        ind = j.get("jobIndustry")
        cleaned.append({
            "id": str(j.get("id", "")),
            "url": j.get("url", ""),
            "title": html.unescape(j.get("jobTitle") or "").strip(),
            "company": html.unescape(j.get("companyName") or "").strip(),
            "level": j.get("jobLevel") or None,
            "industry": html.unescape(ind[0]) if isinstance(ind, list) and ind else None,
            "geo": j.get("jobGeo") or None,
            "salary_min": j.get("salaryMin"),
            "salary_max": j.get("salaryMax"),
            "clean_text": clean_html(j.get("jobDescription")),
        })
    save_json(out_path, cleaned)
    return cleaned


def create_splits(offers, out_path, dev_size, holdout_size, max_per_company, seed):
    dev, holdout, counts, dev_comps = [], [], Counter(), set()
    for o in random.Random(seed).sample(offers, len(offers)):
        c = o["company"]
        if counts[c] >= max_per_company:
            continue
        if len(dev) < dev_size:
            dev.append(o["id"])
            dev_comps.add(c)
            counts[c] += 1
        elif len(holdout) < holdout_size and c not in dev_comps:
            holdout.append(o["id"])
            counts[c] += 1
    splits = {"seed": seed, "max_per_company": max_per_company, "dev_ids": dev, "holdout_ids": holdout}
    save_json(out_path, splits)
    return splits
