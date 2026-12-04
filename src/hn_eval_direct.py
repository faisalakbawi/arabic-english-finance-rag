"""Hard-negative eval without a precomputed embedding matrix: encodes the candidates directly.
Lets any checkpoint be scored (11 candidates x 106 questions) without re-embedding the corpus.
usage: PYTHONPATH=src python src/hn_eval_direct.py <model> <out.json>"""
import json, sys, time
import numpy as np
from sentence_transformers import SentenceTransformer
from retrieval import load_chunks
from embed import prefixes

def main(model_name, out):
    t0 = time.time()
    chunks = load_chunks()
    qs = [json.loads(l) for l in open("eval/questions.jsonl", encoding="utf-8")]
    hn = [json.loads(l) for l in open("eval/hard_negatives.jsonl", encoding="utf-8")]
    m = SentenceTransformer(model_name, device="cpu"); m.max_seq_length = 256
    qp, pp = prefixes(model_name)
    rows = []
    for q, h in zip(qs, hn):
        assert h["gold"] == q["gold_chunk_id"]
        cand = [h["gold"]] + h["negs"]
        v = m.encode([qp + q["question"]], normalize_embeddings=True)[0]
        C = m.encode([pp + chunks[i]["context"] for i in cand], normalize_embeddings=True)
        ds = C @ v
        rows.append({"stratum": q["stratum"], "dense_rank": int(1 + (ds > ds[0]).sum())})
    def agg(rs):
        n = len(rs)
        return {"n": n, "hn@1": sum(1 for r in rs if r["dense_rank"] == 1) / n,
                "hn_mrr": sum(1 / r["dense_rank"] for r in rs) / n,
                "mean_rank": sum(r["dense_rank"] for r in rs) / n}
    strata = sorted({r["stratum"] for r in rows})
    res = {"all": agg(rows), **{s: agg([r for r in rows if r["stratum"] == s]) for s in strata}, "seconds": time.time() - t0}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res["all"], indent=1), flush=True)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
