"""Hard-negative evaluation: can the model rank the gold passage above the passages the base retriever
confused it with? For each eval question, score {gold + up to 10 mined negatives} and report how often
gold comes first (hn@1) and the MRR over that small candidate set. This separates models on an eval
where plain recall@10 is near the ceiling.
usage: PYTHONPATH=src python src/hn_eval.py <emb_name> <model> <out.json>"""
import json, sys, time
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from retrieval import tokenize, load_chunks
from embed import prefixes

def main(emb_name, model_name, out):
    t0 = time.time()
    chunks = load_chunks()
    qs = [json.loads(l) for l in open("eval/questions.jsonl", encoding="utf-8")]
    hn = [json.loads(l) for l in open("eval/hard_negatives.jsonl", encoding="utf-8")]
    emb = np.load(f"data/emb_{emb_name}.npy")
    m = SentenceTransformer(model_name, device="cpu"); m.max_seq_length = 256
    qp, _ = prefixes(model_name)
    bm25 = BM25Okapi([tokenize(c["context"]) for c in chunks])

    rows = []
    for q, h in zip(qs, hn):
        assert h["gold"] == q["gold_chunk_id"]
        cand = [h["gold"]] + h["negs"]
        v = m.encode([qp + q["question"]], normalize_embeddings=True)[0].astype("float32")
        ds = emb[cand] @ v
        bs = bm25.get_scores(tokenize(q["question"]))[cand]
        rows.append({"stratum": q["stratum"],
                     "dense_rank": int(1 + (ds > ds[0]).sum()),
                     "bm25_rank": int(1 + (bs > bs[0]).sum())})

    def agg(rs, key):
        n = len(rs)
        return {"n": n, "hn@1": sum(1 for r in rs if r[key] == 1) / n,
                "hn_mrr": sum(1 / r[key] for r in rs) / n,
                "mean_rank": sum(r[key] for r in rs) / n}
    strata = sorted({r["stratum"] for r in rows})
    res = {k: {"all": agg(rows, k), **{s: agg([r for r in rows if r["stratum"] == s], k) for s in strata}}
           for k in ("dense_rank", "bm25_rank")}
    res["seconds"] = time.time() - t0
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: res[k]["all"] for k in ("dense_rank", "bm25_rank")}, indent=1), flush=True)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
