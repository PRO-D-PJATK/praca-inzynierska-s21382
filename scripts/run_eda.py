import json
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import requests
from bs4 import BeautifulSoup

raw_file = Path("data/raw/raw_offers.json")
fig_dir = Path("reports/figures")
raw_file.parent.mkdir(parents=True, exist_ok=True)
fig_dir.mkdir(parents=True, exist_ok=True)

if not raw_file.exists():
    tags = ["python", "java", "javascript", "devops", "cloud", "aws",
            "docker", "sql", "linux", "data", "security", "backend", "frontend", "qa", "ai"]
    offers = {}
    fetched = 0
    for tag in tags:
        r = requests.get(
            "https://jobicy.com/api/v2/remote-jobs",
            params={"count": 50, "tag": tag},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=20,
        )
        if r.ok:
            for job in r.json().get("jobs", []):
                fetched += 1
                if job.get("url"):
                    offers[job["url"]] = job
        time.sleep(0.5)
        if len(offers) >= 450:
            break
    raw_file.write_text(json.dumps(list(offers.values()), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"fetched={fetched}, unique={len(offers)}, url_dups={fetched - len(offers)}")

df = pd.DataFrame(json.loads(raw_file.read_text(encoding="utf-8")))
raw_cols = list(df.columns)

df["clean_text"] = df["jobDescription"].fillna("").map(lambda x: BeautifulSoup(x, "html.parser").get_text(" "))
df["raw_len"] = df["jobDescription"].fillna("").str.len()
df["clean_len"] = df["clean_text"].str.len()
df["words"] = df["clean_text"].str.split().str.len()
df["tokens"] = (df["words"] * 1.33).round()

print("rows:", len(df), "near_dups:", df.duplicated(["companyName", "jobTitle"]).sum())
print(df[raw_cols].replace("", pd.NA).isna().sum())
print(df[["raw_len", "clean_len", "words", "tokens"]].describe().round(1))
print(df[["raw_len", "clean_len", "words", "tokens"]].skew().round(2))
print(">500 tokens:", (df["tokens"] > 500).sum(), f"({(df['tokens'] > 500).mean() * 100:.1f}%)")
print("unique_titles:", df["jobTitle"].nunique(), "unique_companies:", df["companyName"].nunique())
print(df["companyName"].value_counts().head(5))
print(df["jobLevel"].value_counts(dropna=False))
print(df["jobIndustry"].explode().value_counts().head(5))
print(df["jobGeo"].value_counts().head(5))
print(df[["raw_len", "clean_len", "words", "tokens"]].corr(method="spearman").round(3))

df[raw_cols].replace("", pd.NA).isna().mean().mul(100).sort_values().plot(kind="barh", title="Missing Values (%)")
plt.tight_layout()
plt.savefig(fig_dir / "eda_missing_values.png", dpi=150)
plt.close()

df["tokens"].plot(kind="hist", bins=25, title="Offer Length Distribution (Tokens)")
plt.axvline(500, color="red", linestyle="--")
plt.tight_layout()
plt.savefig(fig_dir / "eda_length_distribution.png", dpi=150)
plt.close()

df["jobLevel"].fillna("Missing").value_counts().plot(kind="barh", title="Job Level Distribution")
plt.tight_layout()
plt.savefig(fig_dir / "eda_job_levels.png", dpi=150)
plt.close()