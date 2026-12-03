"""Retrieval evaluation. usage: python src/evaluate.py <emb_name> <model> <out.json> [--no-rerank]
Metrics per mode: recall@5, recall@10, MRR@10 on the gold chunk; doc_recall@10 on the gold document. Also by stratum."""
import json, sys, time, collections
import numpy as np
from retrieval import Retriever, load_chunks

def main(emb, model, out, rerank=True):
    chunks = load_chunks()
    qs = [json.loads(l) for l in open("eval/questions.jsonl", encoding="utf-8")]
    R = Retriever(chunks, emb, model)
    modes = ["bm25", "dense", "hybrid"] + (["hybrid_rerank"] if rerank else [])
    res = {}
    for mode in modes:
        t = time.time(); rows = []
        for q in qs:
            hits = R.search(q["question"], mode, 10)
            ids = [i for i, _ in hits]
            rank = ids.index(q["gold_chunk_id"]) + 1 if q["gold_chunk_id"] in ids else None
            docs = [chunks[i]["doc_id"] for i in ids]
            rows.append({"stratum": q["stratum"], "rank": rank, "doc_hit": q["gold_doc_id"] in docs})
        def agg(rs):
            n = len(rs)
            return {"n": n, "recall@5": sum(1 for r in rs if r["rank"] and r["rank"] <= 5) / n,
                    "recall@10": sum(1 for r in rs if r["rank"]) / n,
                    "mrr@10": sum(1 / r["rank"] for r in rs if r["rank"]) / n,
                    "doc_recall@10": sum(r["doc_hit"] for r in rs) / n}
        res[mode] = {"all": agg(rows), **{s: agg([r for r in rows if r["stratum"] == s]) for s in sorted({r["stratum"] for r in rows})},
                     "seconds_per_query": (time.time() - t) / len(qs)}
        print(mode, json.dumps(res[mode]["all"]), f'{res[mode]["seconds_per_query"]:.2f}s/q', flush=True)
    json.dump(res, open(out, "w"), indent=1)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], "--no-rerank" not in sys.argv)
