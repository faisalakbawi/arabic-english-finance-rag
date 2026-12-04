"""Mine hard negatives with the BASE retriever, in two parts.
1) Eval questions: top-20 hybrid hits minus the gold chunk -> eval/hard_negatives.jsonl (for hn_eval.py).
2) Training pseudo-queries (same recipe as finetune.py, train documents only): dense top-20 over TRAIN chunks
   only, minus the true chunk and any chunk from the same document -> data/hn_train.jsonl (for finetune_hn.py).
usage: PYTHONPATH=src python src/mine_hardneg.py [n_train_pairs]"""
import json, random, sys, time
import numpy as np
from sentence_transformers import SentenceTransformer
from retrieval import Retriever, load_chunks
from embed import prefixes

random.seed(29)
N_TRAIN = int(sys.argv[1]) if len(sys.argv) > 1 else 2500
K_NEG = 4

chunks = load_chunks()
t0 = time.time()

# --- part 1: eval-question hard negatives (hybrid, base model) ---
R = Retriever(chunks, "e5base", "intfloat/multilingual-e5-small")
qs = [json.loads(l) for l in open("eval/questions.jsonl", encoding="utf-8")]
with open("eval/hard_negatives.jsonl", "w", encoding="utf-8") as f:
    for n, q in enumerate(qs):
        hits = R.search(q["question"], "hybrid", 20)
        negs = [i for i, _ in hits if i != q["gold_chunk_id"]][:10]
        f.write(json.dumps({"qid": n, "stratum": q["stratum"], "gold": q["gold_chunk_id"], "negs": negs}) + "\n")
print(f"eval hard negatives mined for {len(qs)} questions in {time.time()-t0:.0f}s", flush=True)
del R

# --- part 2: training hard negatives (dense over train-only pool) ---
m = SentenceTransformer("intfloat/multilingual-e5-small", device="cpu"); m.max_seq_length = 128
qp, pp = prefixes("e5")
train_idx = [i for i, c in enumerate(chunks) if c["doc_id"] % 10 != 0]
doc_of = np.array([chunks[i]["doc_id"] for i in train_idx])
emb = np.load("data/emb_e5base.npy")[train_idx]          # train-only pool: eval chunks can never be negatives

en, ar = [], []
for i in train_idx:
    c = chunks[i]
    if c["source"] == "wikipedia":
        q = c["title"] + (f" ({c['section']})" if c["section"] else "")
        en.append((q, i))
    else:
        w = c["text"].split()
        if len(w) < 40: continue
        ar.append((" ".join(w[:12]), i))
random.shuffle(en); random.shuffle(ar)
pairs = en[:N_TRAIN // 2] + ar[:N_TRAIN // 2]; random.shuffle(pairs)
print(f"{len(en)} en, {len(ar)} ar available; mining negatives for {len(pairs)} pseudo-queries", flush=True)

with open("data/hn_train.jsonl", "w", encoding="utf-8") as f:
    B = 64
    pool_row = {cid: r for r, cid in enumerate(train_idx)}
    for s in range(0, len(pairs), B):
        batch = pairs[s:s + B]
        qv = m.encode([qp + q for q, _ in batch], normalize_embeddings=True, show_progress_bar=False).astype("float32")
        sims = qv @ emb.T
        for (q, pos), row in zip(batch, sims):
            row[pool_row[pos]] = -1
            row[doc_of == chunks[pos]["doc_id"]] = -1   # same-document chunks are near-duplicates, not negatives
            top = np.argsort(-row)[:K_NEG]
            f.write(json.dumps({"q": q, "pos": pos, "negs": [int(train_idx[r]) for r in top]}) + "\n")
        print(f"mined {min(s+B, len(pairs))}/{len(pairs)} t={time.time()-t0:.0f}s", flush=True)
print("done", flush=True)
