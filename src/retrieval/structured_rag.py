from sentence_transformers import SentenceTransformer
from src.extraction.rule_parser import parse_offer

class StructuredRAG:
    def __init__(self, recs, model_name="BAAI/bge-m3", boost=0.15):
        self.recs, self.boost = recs, boost
        self.model = SentenceTransformer(model_name)
        texts = [f"{r['title']}. {r['data']['role_summary']} {', '.join(r['data']['mandatory_skills'] + r['data']['nice_to_have_skills'])}" for r in recs]
        self.embs = self.model.encode(texts, normalize_embeddings=True)

    def search(self, query, top_k=10):
        sims = self.embs @ self.model.encode(query, normalize_embeddings=True)
        q_sk = set(parse_offer(query)["skills"])
        hits = []
        for r, sim in zip(self.recs, sims):
            d = r["data"]
            sk = set(d["mandatory_skills"] + d["nice_to_have_skills"])
            score = float(sim) + (self.boost * len(q_sk & sk) / len(q_sk) if q_sk else 0)
            if d["role_category"] in ("sales_marketing", "support") and not any(w in query.lower() for w in ("sales", "marketing", "support")):
                score -= 0.25
            hits.append({"offer_id": r["id"], "score": round(score, 4), "title": r["title"]})
        return sorted(hits, key=lambda x: x["score"], reverse=True)[:top_k]
