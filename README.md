# Arabic + English finance RAG search

A retrieval system over Arabic finance/economy news and English finance Wikipedia articles, with a measured evaluation, a fine-tuning experiment, and a small FastAPI service with a web UI. It returns ranked passages with their sources. It does **not** generate answers (no LLM: free tools and a 2-core, 2 GB CPU machine only).

Built with AI assistance. Everything below ran on a 2-core CPU with about 2 GB of RAM, which shaped many choices and caused several of the failures listed further down.

![English query](docs/ui_en.png)
![Arabic query](docs/ui_ar.png)

## Data

| Source | Documents | Chunks | Licence |
|---|---|---|---|
| English Wikipedia (finance, economics, central banks, inflation, crypto-related pages), `wikimedia/wikipedia` 20231101 | 4,722 | 21,127 | CC BY-SA 4.0 (title and URL kept for attribution) |
| Arabic economy/technology news sample, `Mohamed-almansop/Arabic-Multidomain-News-Dataset` | 2,400 | 5,773 | MIT per its dataset card |

Total 26,900 chunks of about 150 words with 30 words overlap. The Arabic news corpus has no titles or URLs: the first sentence is used as the title.
**Arabic Wikipedia is not included.** Its search index on the Hugging Face datasets-server never finished loading during the session, so the Arabic side is news only.

## Architecture

```
collect_*.py -> chunk.py -> embed.py (multilingual-e5-small) -> data/emb_e5base.npy
                                   |
query -> BM25 (Arabic-normalised tokens) ----+
     \-> e5-small dense (cosine) ------------+--> reciprocal rank fusion (k=60) -> top-k passages
                                   FastAPI: /search /health /stats, LRU cache, JSON request log, HTML UI
```

- BM25 uses light Arabic normalisation (diacritics, alef variants, definite article/prefix stripping).
- Dense retrieval uses `intfloat/multilingual-e5-small` with `query:`/`passage:` prefixes.
- Hybrid = reciprocal rank fusion of the two lists.
- The service caches results in an in-memory LRU (default 512 queries) and writes one JSON line per request to `logs/requests.jsonl` (query, status, latency). `/stats` shows cache hits and p50/p95 latency.

## Evaluation

106 questions I wrote by hand (with AI assistance) from **held-out** documents (doc_id % 10 == 0): 65 English Wikipedia, 41 Arabic news. Each has one gold passage. Questions: `eval/questions.jsonl`. Raw numbers: `results/*.json`.

Base model (multilingual-e5-small, no fine-tuning), all 106 questions:

| Method | Recall@5 | Recall@10 | MRR@10 | Doc recall@10 | s/query |
|---|---|---|---|---|---|
| BM25 | 0.953 | 0.972 | 0.696 | 0.991 | 0.07 |
| Dense | 0.953 | 0.972 | 0.751 | 0.981 | 0.02 |
| **Hybrid (used by the app)** | 0.962 | 0.962 | **0.757** | 0.991 | 0.10 |

By subset (Recall@10 / MRR@10): English Wikipedia: all methods 1.00 recall, MRR 0.67 (BM25), 0.72 (dense), 0.74 (hybrid). Arabic news: 0.93 / 0.73 (BM25), 0.93 / 0.81 (dense), 0.90 / 0.79 (hybrid).

**How to read this.** Recall is close to the ceiling, so the eval is easy for this corpus size and cannot separate the methods well. With only 106 questions, differences of 1 to 2 points are noise. Arabic news has many near-duplicate market reports (daily exchange-rate posts), so gold-passage recall is probably understated for Arabic; doc recall is reported for that reason. The questions were written by me from the same passages they test, which favours lexical overlap.

## Fine-tuning experiment (negative result)

I fine-tuned multilingual-e5-small with MultipleNegativesRankingLoss on 4,000 weakly supervised pairs from training documents only (doc_id % 10 != 0, so no overlap with eval documents). Pseudo queries: Wikipedia "Title (section)" and the first 12 words of an Arabic news article, with the rest as the passage. Then I re-embedded all 26,900 chunks and re-ran the same evaluation.

| | Base | Fine-tuned |
|---|---|---|
| Dense Recall@10 | 0.972 | 0.915 |
| Dense MRR@10 | 0.751 | 0.667 |
| Hybrid Recall@10 | 0.962 | 0.972 |
| Hybrid MRR@10 | 0.757 | 0.734 |

**Fine-tuning made dense retrieval worse**, so the service uses the base model. Likely reasons (not tested): the pseudo queries (titles, headlines) do not look like real questions; and to fit in 2 GB of RAM I had to freeze the word embeddings and the lower 6 transformer layers, use batch size 8 (few in-batch negatives), and resume the run 4 times, which restarts the optimizer and learning-rate schedule each time. Code: `src/finetune.py` (a manual training loop, because `SentenceTransformer.fit` needs the `datasets` package).

## Round 2: hard negatives (also a negative result)

Round 1 left two problems: recall was too close to the ceiling to separate the methods, and the fine-tune used only random in-batch negatives. Round 2 fixes the metric and tests the standard fix, explicit hard negatives.

**A harder metric.** For each of the 106 eval questions I mined the passages the base hybrid retriever confused with the gold one (top-20 hybrid hits, gold removed, 10 kept: `eval/hard_negatives.jsonl`). `hn@1` is how often the gold passage scores above all 10 of its hard negatives; `hn MRR` is the MRR over that candidate set. On this metric the methods finally separate: dense base 0.604 vs BM25 0.472, where recall@10 had them at 0.972 vs 0.971.

**Hard-negative fine-tuning.** `src/mine_hardneg.py` mined training negatives the same way: 2,500 pseudo-queries (same recipe as round 1, train documents only) with 4 dense hard negatives each (dense top-20 over train chunks only; same-document chunks excluded, so near-duplicates are never used as negatives). `src/finetune_hn.py` trains with InfoNCE over [positive + 4 negatives], same frozen-layer setup as round 1, batch 4 (batch 8 ran out of RAM).

| Model | Dense hn@1 | Dense hn MRR | Dense Recall@5 | Dense Recall@10 | Dense MRR@10 |
|---|---|---|---|---|---|
| Base e5-small | **0.604** | **0.758** | **0.953** | **0.972** | **0.751** |
| Round 1 (in-batch negatives) | 0.528 | 0.702 | 0.896 | 0.915 | 0.667 |
| Round 2, early (100 of 625 steps) | 0.509 | 0.700 | not measured | not measured | not measured |
| Round 2, full (hard negatives) | 0.396 | 0.598 | 0.783 | 0.849 | 0.530 |

(BM25 hn@1 = 0.472, hn MRR = 0.704; BM25 does not change with embedding training. The early checkpoint was scored by encoding the candidates directly, `src/hn_eval_direct.py`, so the corpus was not re-embedded for it and its standard metrics are missing. Raw numbers: `results/hn_*.json`, `results/finetuned_hn.json`.)

**Hard negatives made it worse, and more training makes it monotonically worse**: hn@1 falls 0.604 -> 0.509 (100 steps) -> 0.396 (625 steps), and the training loss ends near 0.1, meaning the model fully fits the 2,500 pseudo-queries. My read: the bottleneck is the pseudo-queries (titles and headlines), not the negatives. The model learns to tell its training pairs apart while drifting away from what real questions look like, and with the embedding matrix and the lower 6 layers frozen there is little capacity to recover. The service still uses the base model. Hard-negative mining is still useful here: as an evaluation tool (`src/hn_eval.py`), which is the part of this round that worked.

## What failed or is missing

- Arabic Wikipedia not collected (index never ready), see above.
- The cross-encoder reranker (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) was implemented (`src/retrieval.py`) but gets OOM-killed on this 2 GB machine during evaluation, so there is **no reranker result**.
- Fine-tuning hurt (above). Round 2 with explicit mined hard negatives hurt more, monotonically with training length (above).
- Corpus coverage is thin on crypto: for example there is no Bitcoin or stablecoin article in the Wikipedia sample, so such queries return loosely related pages. The collector was search-based, not a full crawl.
- No generated answers, no answer-quality evaluation, only retrieval metrics.
- The Docker image and compose file were written but **not built or run** in my environment (no Docker available). The app itself was run with uvicorn and tested (5 tests, `pytest`).
- Embedding 26,900 chunks took roughly 50 minutes of CPU time per model.

## Run it

```bash
pip install -r requirements.txt
# build the index (several hours of wall time on a small CPU; resumable)
python src/collect_wikipedia.py; python src/collect_news_ar.py; python src/chunk.py
EMBED_BUDGET=3000 PYTHONPATH=src python src/embed.py intfloat/multilingual-e5-small e5base   # re-run until it finishes
PYTHONPATH=src python -m uvicorn app:app --app-dir src --port 8000    # http://localhost:8000
PYTHONPATH=src python -m pytest tests
PYTHONPATH=src python src/evaluate.py e5base intfloat/multilingual-e5-small results/baseline.json --no-rerank
```

Check each script's header for arguments. Docker: `docker compose up --build` expects the built `data/` directory next to the compose file.

## Licence

Code: MIT. Data: Wikipedia text is CC BY-SA 4.0; the Arabic news corpus is MIT per its dataset card. The data itself is not in this repository.
