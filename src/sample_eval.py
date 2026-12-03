"""Sample candidate chunks for eval questions from held-out docs only (doc_id % 10 == 0). Deterministic."""
import json, random, sys
random.seed(7)
chunks = [json.loads(l) for l in open("data/chunks.jsonl", encoding="utf-8")]
cand = {"en_wiki": [], "ar_news": []}
for c in chunks:
    if c["doc_id"] % 10 != 0: continue
    if len(c["text"].split()) < 90: continue
    key = "en_wiki" if c["source"] == "wikipedia" else "ar_news"
    cand[key].append(c)
out = {}
for k, v in cand.items():
    # at most one chunk per doc so questions cover many documents
    seen, pick = set(), []
    random.shuffle(v)
    for c in v:
        if c["doc_id"] in seen: continue
        seen.add(c["doc_id"]); pick.append(c)
    out[k] = pick[:90]
    print(k, len(v), "->", len(out[k]), file=sys.stderr)
json.dump(out, open("eval/candidates.json", "w", encoding="utf-8"), ensure_ascii=False)
