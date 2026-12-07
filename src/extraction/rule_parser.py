import re

SKILLS = [
    "python", "java", "javascript", "typescript", "rust", "c++", "c#", ".net", "sql",
    "postgresql", "mysql", "mongodb", "redis", "docker", "kubernetes", "terraform",
    "ansible", "linux", "bash", "aws", "azure", "gcp", "ci/cd", "git", "jenkins",
    "github actions", "react", "node.js", "django", "fastapi", "spring", "graphql",
    "rest", "kafka", "spark", "airflow", "snowflake", "pytorch", "tensorflow", "llm",
    "rag", "selenium", "playwright", "cypress", "prometheus", "grafana", "datadog",
    "siem", "owasp"
]
ALIASES = {
    "js": "javascript", "ts": "typescript", "golang": "go", "postgres": "postgresql",
    "k8s": "kubernetes", "ubuntu": "linux", "google cloud": "gcp", "nodejs": "node.js"
}
Y_RE = re.compile(r"(\d{1,2})\s*(?:\+|-\s*\d{1,2})?\s+years?(?:\s+of)?\s+(?:\w+\s+){0,3}experience", re.I)

def parse_offer(text):
    low = text.lower()
    found = {s for s in SKILLS if re.search(rf"(?<![a-z0-9]){re.escape(s)}(?![a-z0-9])", low)}
    found |= {v for k, v in ALIASES.items() if re.search(rf"(?<![a-z0-9]){re.escape(k)}(?![a-z0-9])", low)}
    if re.search(r"(?<![A-Za-z0-9])Go(?![A-Za-z0-9])", text):
        found.add("go")
    yrs = [int(x) for x in Y_RE.findall(text) if 1 <= int(x) <= 15]
    return {"skills": sorted(found), "min_years_experience": min(yrs) if yrs else None}
