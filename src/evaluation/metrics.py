import math
from scipy.stats import wilcoxon

def ndcg_at_k(rels, ideal_pool, k):
    dcg = sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(rels[:k]))
    idcg = sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(sorted(ideal_pool, reverse=True)[:k]))
    return dcg / idcg if idcg > 0 else 0.0

def mrr_score(rels, k=10):
    for i, r in enumerate(rels[:k], 1):
        if r == 2:
            return 1.0 / i
    return 0.0

def wilcoxon_p(a, b):
    if all(abs(x - y) < 1e-12 for x, y in zip(a, b)):
        return 1.0
    return float(wilcoxon(a, b).pvalue)
