"""Fine-tune round 2: multilingual-e5-small with EXPLICIT mined hard negatives (data/hn_train.jsonl,
from src/mine_hardneg.py), unlike round 1 (src/finetune.py), which relied on in-batch random negatives.
Per step: B queries x (1 positive + K hard negatives), InfoNCE with scale 20 over those K+1 candidates.
Same memory constraints as round 1: word embeddings and the lower 6 layers frozen, CPU, batch 8.
Resumable: saves every 10 steps; EMBED_BUDGET=seconds stops cleanly for a later resume.
usage: EMBED_BUDGET=secs PYTHONPATH=src python src/finetune_hn.py <out dir> [max_steps]"""
import json, random, sys, time, os, gc
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

random.seed(31); torch.manual_seed(31); torch.set_num_threads(2)
out = sys.argv[1]
CAP = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9   # optional: stop and save after CAP steps (early-checkpoint experiments)
triplets = [json.loads(l) for l in open("data/hn_train.jsonl", encoding="utf-8")]
chunks = [json.loads(l) for l in open("data/chunks.jsonl", encoding="utf-8")]
random.shuffle(triplets)
B, K = 4, 4
steps = len(triplets) // B
budget = float(os.environ.get("EMBED_BUDGET", 1e9)); t0 = time.time()
state = out + "/_step.txt"; start = 0
m = SentenceTransformer(out if os.path.exists(state) else "intfloat/multilingual-e5-small", device="cpu"); m.max_seq_length = 128
if os.path.exists(state): start = int(open(state).read())
for n_, p_ in m.named_parameters():
    if 'word_embeddings' in n_ or 'embeddings.' in n_ or any(f'layer.{i}.' in n_ for i in range(6)): p_.requires_grad = False
opt = torch.optim.AdamW([p_ for p_ in m.parameters() if p_.requires_grad], lr=2e-5)
del chunks
gc.collect(); m.train()
def enc(texts):
    f = m.tokenizer(texts, padding=True, truncation=True, max_length=96, return_tensors="pt"); o = m(dict(f))["sentence_embedding"]; return F.normalize(o, dim=-1)
# load chunk texts lazily, once
_texts = None
def texts():
    global _texts
    if _texts is None:
        _texts = [json.loads(l)["text"] for l in open("data/chunks.jsonl", encoding="utf-8")]
    return _texts
if start >= steps: print("already done"); sys.exit()
print(f"{len(triplets)} triplets, {steps} steps, start at {start}", flush=True)
for s in range(start, min(steps, CAP)):
    batch = triplets[s*B:(s+1)*B]
    tx = texts()
    q = enc(["query: " + b["q"] for b in batch])
    p = enc(["passage: " + tx[b["pos"]] for b in batch])
    neg = enc(["passage: " + tx[n] for b in batch for n in b["negs"][:K]])
    qn = q.repeat_interleave(K, 0)
    pos_sim = (q * p).sum(-1)
    neg_sim = (qn * neg).sum(-1).view(B, K)
    logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1) * 20.0
    loss = F.cross_entropy(logits, torch.zeros(B, dtype=torch.long))
    loss.backward(); opt.step(); opt.zero_grad()
    for g in opt.param_groups: g["lr"] = 2e-5 * min(1.0, (s+1)/10) * (1 - s/steps)
    print(f"step {s+1}/{steps} loss {loss.item():.3f} t={time.time()-t0:.0f}s", flush=True)
    if (s+1) % 10 == 0 or time.time()-t0 > budget or s+1 == min(steps, CAP):
        m.save(out); open(state, "w").write(str(s+1))
    if time.time()-t0 > budget: print("budget reached, resume"); break
