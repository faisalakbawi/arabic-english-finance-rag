"""FastAPI search service over the Arabic/English finance RAG index (hybrid BM25 + multilingual-e5-small, reciprocal rank fusion)."""
import json, logging, os, sys, time, uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, str(Path(__file__).parent))
from retrieval import Retriever, load_chunks

ROOT = Path(__file__).resolve().parent.parent
MODEL = os.environ.get("RAG_MODEL", "intfloat/multilingual-e5-small")
EMB = os.environ.get("RAG_EMB", "e5base")
CACHE_SIZE = int(os.environ.get("RAG_CACHE_SIZE", "512"))
LOG_PATH = os.environ.get("RAG_LOG", str(ROOT / "logs" / "requests.jsonl"))

Path(LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
log = logging.getLogger("rag")
log.setLevel(logging.INFO)
if not log.handlers:
    log.addHandler(logging.StreamHandler(sys.stdout))
    log.addHandler(logging.FileHandler(LOG_PATH, encoding="utf-8"))
    for h in log.handlers: h.setFormatter(logging.Formatter("%(message)s"))

class LRU:
    def __init__(self, n): self.n, self.d, self.hits, self.misses = n, OrderedDict(), 0, 0
    def get(self, k):
        if k in self.d: self.d.move_to_end(k); self.hits += 1; return self.d[k]
        self.misses += 1
    def put(self, k, v):
        self.d[k] = v; self.d.move_to_end(k)
        while len(self.d) > self.n: self.d.popitem(last=False)

state = {}

@asynccontextmanager
async def lifespan(app):
    os.chdir(ROOT)
    chunks = load_chunks()
    state["chunks"] = chunks
    state["R"] = Retriever(chunks, EMB, MODEL)
    state["cache"] = LRU(CACHE_SIZE)
    state["started"] = time.time(); state["n"] = 0; state["lat"] = []
    yield

app = FastAPI(title="Finance RAG (Arabic + English)", lifespan=lifespan)

@app.middleware("http")
async def access_log(request: Request, call_next):
    t = time.time(); rid = uuid.uuid4().hex[:8]
    resp = await call_next(request)
    if request.url.path != "/health":
        log.info(json.dumps({"ts": round(t, 3), "id": rid, "path": request.url.path, "q": request.query_params.get("q"),
                             "status": resp.status_code, "ms": round((time.time() - t) * 1000, 1)}, ensure_ascii=False))
    return resp

@app.get("/health")
def health(): return {"status": "ok", "chunks": len(state.get("chunks", []))}

@app.get("/stats")
def stats():
    c = state["cache"]; lat = sorted(state["lat"]) or [0.0]
    return {"chunks": len(state["chunks"]), "model": MODEL, "uptime_s": round(time.time() - state["started"]),
            "searches": state["n"], "cache": {"size": len(c.d), "hits": c.hits, "misses": c.misses},
            "latency_ms": {"p50": lat[len(lat) // 2], "p95": lat[int(len(lat) * 0.95) - 1 if len(lat) > 1 else 0]}}

@app.get("/search")
def search(q: str = Query(..., min_length=2, max_length=300), k: int = Query(5, ge=1, le=20),
           mode: str = Query("hybrid", pattern="^(bm25|dense|hybrid)$")):
    key = (q.strip(), k, mode)
    t = time.time()
    hit = state["cache"].get(key)
    if hit is None:
        ranked = state["R"].search(q, mode, k)
        hit = [{"rank": r + 1, "score": round(s, 4), **{f: state["chunks"][i][f] for f in ("title", "section", "lang", "source", "url")},
                "text": state["chunks"][i]["text"][:700]} for r, (i, s) in enumerate(ranked)]
        state["cache"].put(key, hit); cached = False
    else: cached = True
    ms = round((time.time() - t) * 1000, 1)
    state["n"] += 1; state["lat"] = (state["lat"] + [ms])[-1000:]
    return {"query": q, "mode": mode, "cached": cached, "latency_ms": ms, "results": hit}

app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
@app.get("/")
def index(): return FileResponse(ROOT / "static" / "index.html")
