"""Fine-tune multilingual-e5-small with MultipleNegativesRankingLoss on weakly supervised (query, passage) pairs.
Training uses ONLY documents with doc_id % 10 != 0. Eval questions come from doc_id % 10 == 0 documents, so there is no leakage.
Pseudo queries: English Wikipedia -> "Title (section)" ; Arabic news -> the first 12 words (headline-like) with the passage = the rest.
usage: EMBED_BUDGET=secs python src/finetune.py <out dir> [n_pairs]   (resumable: saves every 10 steps, manual MNRL loop)"""
import json, random, sys, time
import torch
import os
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

random.seed(13); torch.manual_seed(13); torch.set_num_threads(2)
out = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
chunks = [json.loads(l) for l in open("data/chunks.jsonl", encoding="utf-8")]
en, ar = [], []
for c in chunks:
    if c["doc_id"] % 10 == 0: continue
    if c["source"] == "wikipedia":
        q = c["title"] + (f" ({c['section']})" if c["section"] else "")
        en.append(("query: " + q, "passage: " + c["text"]))
    else:
        w = c["text"].split()
        if len(w) < 40: continue
        ar.append(("query: " + " ".join(w[:12]), "passage: " + " ".join(w[12:])))
random.shuffle(en); random.shuffle(ar)
pairs = en[:N // 2] + ar[:N // 2]; random.shuffle(pairs)
print(len(en), len(ar), "available;", len(pairs), "used", flush=True)
BS = int(os.environ.get("BS", 16)); steps = len(pairs) // BS; budget = float(os.environ.get("EMBED_BUDGET", 1e9)); t0 = time.time()
state = out + "/_step.txt"; start = 0
m = SentenceTransformer(out if os.path.exists(state) else "intfloat/multilingual-e5-small", device="cpu"); m.max_seq_length = 128
if os.path.exists(state): start = int(open(state).read())
for n_, p_ in m.named_parameters():
    if 'word_embeddings' in n_ or 'embeddings.' in n_ or any(f'layer.{i}.' in n_ for i in range(6)): p_.requires_grad = False  # 250k-vocab matrix: frozen to fit in 2 GB RAM
opt = torch.optim.AdamW([p_ for p_ in m.parameters() if p_.requires_grad], lr=2e-5)
del chunks, en, ar
if start >= steps: print("already done"); sys.exit()
import gc; gc.collect(); m.train(); print("start loop", flush=True)
def enc(texts):
    f = m.tokenizer(texts, padding=True, truncation=True, max_length=96, return_tensors="pt"); o = m(dict(f))["sentence_embedding"]; return F.normalize(o, dim=-1)
for s in range(start, steps):
    b = pairs[s*BS:(s+1)*BS]
    q = enc([x[0] for x in b]); p = enc([x[1] for x in b])
    sc = q @ p.T * 20.0
    loss = F.cross_entropy(sc, torch.arange(len(b)))
    loss.backward(); opt.step(); opt.zero_grad()
    for g in opt.param_groups: g["lr"] = 2e-5 * min(1.0, (s+1)/10) * (1 - s/steps)
    print(f"step {s+1}/{steps} loss {loss.item():.3f} t={time.time()-t0:.0f}s", flush=True)
    if (s+1) % 10 == 0 or time.time()-t0 > budget or s+1 == steps:
        m.save(out); open(state, "w").write(str(s+1))
    if time.time()-t0 > budget: print("budget reached, resume"); break
