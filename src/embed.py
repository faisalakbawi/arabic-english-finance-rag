"""Embed all chunks with a sentence-transformers model and save a float32 matrix. Resumable: work is done in shards
saved under data/shards_<out>/, and each run stops after a time budget (env EMBED_BUDGET seconds), so it can be re-run until done.
usage: python src/embed.py <model name or path> <out name>"""
import json, sys, time, os
import numpy as np
from sentence_transformers import SentenceTransformer

SHARD = 1000
def prefixes(model_name: str):
    return ("query: ", "passage: ") if "e5" in model_name.lower() else ("", "")

def main(model_name, out):
    budget = float(os.environ.get("EMBED_BUDGET", "1e9")); t0 = time.time()
    chunks = [json.loads(l) for l in open("data/chunks.jsonl", encoding="utf-8")]
    d = f"data/shards_{out}"; os.makedirs(d, exist_ok=True)
    m = SentenceTransformer(model_name, device="cpu"); m.max_seq_length = 256
    _, p = prefixes(model_name)
    order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]["context"]))   # similar lengths per batch pad less
    n_shards = (len(order) + SHARD - 1) // SHARD
    for s in range(n_shards):
        f = f"{d}/{s:03d}.npy"
        if os.path.exists(f): continue
        if time.time() - t0 > budget: print(f"paused at shard {s}/{n_shards}"); return
        idx = order[s * SHARD:(s + 1) * SHARD]
        e = m.encode([p + chunks[i]["context"] for i in idx], batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        np.save(f, e.astype("float32"))
    mat = np.zeros((len(chunks), e.shape[1]), dtype="float32")
    for s in range(n_shards):
        mat[order[s * SHARD:(s + 1) * SHARD]] = np.load(f"{d}/{s:03d}.npy")
    np.save(f"data/emb_{out}.npy", mat)
    print(f"{len(chunks)} chunks embedded with {model_name} -> data/emb_{out}.npy")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
