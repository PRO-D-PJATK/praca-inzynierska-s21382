import csv
from pathlib import Path

p = Path("data/evaluation/blind_eval_new.csv")
rows = list(csv.DictReader(p.open(encoding="utf-8-sig")))
cols = list(rows[0].keys())

for i, r in enumerate(rows, 1):
    if r["relevance"].strip() in ("0", "1", "2"):
        continue
    print(f"\n[{i}/{len(rows)}] ({r['query_id']}) Q: {r['query']}")
    print(f"OFFER: {r['title']} | {r['company']} | {r['level']} | {r['industry']}")
    print(f"TEXT : {r['snippet']}")
    while (v := input("Ocena (0/1/2): ").strip()) not in ("0", "1", "2"):
        pass
    r["relevance"] = v
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

print("Gotowe! Wszystkie oceny zapisane.")
