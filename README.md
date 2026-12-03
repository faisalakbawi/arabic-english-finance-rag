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

## What failed or is missing

- Arabic Wikipedia not collected (index never ready), see above.
- The cross-encoder reranker (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) was implemented (`src/retrieval.py`) but gets OOM-killed on this 2 GB machine during evaluation, so there is **no reranker result**.
- Fine-tuning hurt (above). No larger-scale fine-tuning was attempted.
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
