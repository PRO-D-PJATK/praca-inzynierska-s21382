import csv, json, msvcrt, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.extraction.rule_parser import parse_offer

csv_path = ROOT / "data/evaluation/blind_eval.csv"
by_id = {o["id"]: o for o in json.loads((ROOT / "data/interim/clean_offers.json").read_text(encoding="utf-8"))}
with open(csv_path, encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))
fields = list(rows[0].keys())

def save():
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

print("Keys: [0/1/2] grade instantly | [m] more text | [q] quit")
for i, r in enumerate(rows, 1):
    if r["relevance"] in {"0", "1", "2"}:
        continue
    o = by_id[r["offer_id"]]
    sk = ", ".join(parse_offer(o["clean_text"])["skills"][:12]) or "-"
    print(f"\n[{i}/{len(rows)}] {r['query_id']} ({r['query_type']}): {r['query']}")
    print(f"  -> {o['title']} | {o['company']} | {o['industry']} | {o['level']}")
    print(f"  -> skills: {sk}")
    while True:
        ch = msvcrt.getwch().lower()
        if ch == "m":
            print("\n" + o["clean_text"][:1200] + "\n")
        elif ch in {"q", "\x03"}:
            save(); print("Saved."); raise SystemExit
        elif ch in {"0", "1", "2"}:
            print(f"  => {ch}")
            r["relevance"] = ch; save(); break

print("Done!")
