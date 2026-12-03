"""Retrieval components: BM25, dense (bi-encoder), hybrid (reciprocal rank fusion) and cross-encoder reranking."""
import json, re
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from embed import prefixes

AR_DIAC = re.compile(r"[\u064B-\u0652\u0640]")
def tokenize(t: str):
    t = AR_DIAC.sub("", t.lower())
    t = re.sub("[إأآ]", "ا", t).replace("ى", "ي")
    toks = re.findall(r"\w+", t)
    # light Arabic prefix stripping (definite article and common one-letter conjunctions/prepositions)
    out = []
    for w in toks:
        if re.match(r"^[\u0600-\u06FF]+$", w):
            for pre in ("وال", "بال", "كال", "فال", "لل", "ال"):
                if w.startswith(pre) and len(w) - len(pre) >= 3: w = w[len(pre):]; break
        out.append(w)
    return out

def load_chunks(path="data/chunks.jsonl"):
    return [json.loads(l) for l in open(path, encoding="utf-8")]

class Retriever:
    def __init__(self, chunks, emb_name: str, model_name: str, rerank_model="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c["context"]) for c in chunks])
        self.emb = np.load(f"data/emb_{emb_name}.npy")
        self.model = SentenceTransformer(model_name, device="cpu")
        self.qp, _ = prefixes(model_name)
        self._rerank_name, self._ce = rerank_model, None

    def bm25_search(self, q, k=50):
        s = self.bm25.get_scores(tokenize(q))
        idx = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in idx]

    def dense_search(self, q, k=50):
        v = self.model.encode([self.qp + q], normalize_embeddings=True)[0]
        s = self.emb @ v
        idx = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in idx]

    def hybrid_search(self, q, k=50, rrf_k=60):
        score = {}
        for ranked in (self.bm25_search(q, 100), self.dense_search(q, 100)):
            for r, (i, _) in enumerate(ranked):
                score[i] = score.get(i, 0.0) + 1.0 / (rrf_k + r + 1)
        return sorted(score.items(), key=lambda t: -t[1])[:k]

    def rerank(self, q, cands, k=10, pool=30):
        if self._ce is None: self._ce = CrossEncoder(self._rerank_name, device="cpu")
        cands = cands[:pool]
        s = self._ce.predict([(q, self.chunks[i]["text"]) for i, _ in cands], batch_size=16)
        order = np.argsort(-s)[:k]
        return [(cands[j][0], float(s[j])) for j in order]

    def search(self, q, mode="hybrid_rerank", k=10):
        if mode == "bm25": return self.bm25_search(q, k)
        if mode == "dense": return self.dense_search(q, k)
        if mode == "hybrid": return self.hybrid_search(q, k)
        if mode == "hybrid_rerank": return self.rerank(q, self.hybrid_search(q, 50), k)
        raise ValueError(mode)
