import re
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator
from src.extraction.rule_parser import ALIASES

EXTRA = {**ALIASES, "apache spark": "spark", "amazon web services": "aws",
         "google cloud platform": "gcp", "restful apis": "rest", "rest apis": "rest"}
CATS = {"software_engineering", "devops_infrastructure", "data_ai", "cybersecurity",
        "qa_testing", "design_ux", "product_operations", "sales_marketing", "support", "other"}

class StructuredOffer(BaseModel):
    role_summary: str = Field(min_length=15, max_length=700)
    role_category: str = "other"
    mandatory_skills: List[str] = []
    nice_to_have_skills: List[str] = []
    min_years_experience: Optional[int] = None
    soft_skills: List[str] = []

    @field_validator("mandatory_skills", "nice_to_have_skills", "soft_skills", mode="before")
    @classmethod
    def clean_list(cls, v):
        out = []
        for item in ([v] if isinstance(v, str) else (v or [])):
            for p in re.split(r"[,;()]|\s+or\s+", str(item)):
                for x in ([p] if p.strip().lower() == "ci/cd" else p.split("/")):
                    s = EXTRA.get(re.sub(r"\s+", " ", x.strip().lower()).strip(".,;:/()[]\"'"), None) or re.sub(r"\s+", " ", x.strip().lower()).strip(".,;:/()[]\"'")
                    if s and len(s) <= 40 and s not in out: out.append(s)
        return out

    @field_validator("min_years_experience", mode="before")
    @classmethod
    def clean_years(cls, v):
        m = re.search(r"\d{1,2}", str(v)) if v is not None else None
        return int(m.group()) if m and int(m.group()) <= 20 else None

    @field_validator("role_category", mode="before")
    @classmethod
    def clean_cat(cls, v):
        s = str(v).strip().lower().replace(" ", "_").replace("-", "_")
        return s if s in CATS else "other"
