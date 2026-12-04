from fastapi import FastAPI, HTTPException, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from pydantic import BaseModel
from typing import List, Optional
from urllib.parse import quote
import os
import time
import base64
import io

import httpx
import numpy as np
import torch
from PIL import Image

from app.backend import accounts, db, zip_export
from app.backend.search_engine import MistralSearchEngine, VisualSearchEngine

ENV = os.environ.get("ENV", "local")
HF_SOURCE_DATASET = os.environ.get("HF_SOURCE_DATASET", "Mitsua/art-museums-pd-440k")

# Eager startup: load the model + index before accepting requests
@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init()
    if not accounts.enabled():
        print("[startup] accounts disabled: set AUTH_SECRET and PUBLIC_BASE_URL")
    print(f"[startup] Loading search engines: {', '.join(engines)} (default {DEFAULT_MODEL})...")
    t0 = time.time()
    try:
        load_engines()
        print(f"[startup] Ready in {time.time() - t0:.1f}s")
    except Exception as e:
        print(f"[startup] ERROR: {e}")
    yield
    # Nothing to tear down

_public_docs = {} if ENV != "production" else {"docs_url": None, "redoc_url": None, "openapi_url": None}
app = FastAPI(title="Art Visual Search", lifespan=lifespan, **_public_docs)

# Search stays callable from any origin, but never with the session cookie:
# account routes only work from the site itself.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Missing"],
)

# Search engines, one per image model: GLANE_MODELS="clip,mistral" runs both side by side.
# The first one listed loads the metadata (shared with the others) and is the fallback.
ENGINE_CLASSES = {"clip": VisualSearchEngine, "mistral": MistralSearchEngine}
MODELS = [m.strip() for m in os.environ.get("GLANE_MODELS", "clip").split(",") if m.strip() in ENGINE_CLASSES] or ["clip"]
engines = {m: ENGINE_CLASSES[m]() for m in MODELS}
search_engine = engines[MODELS[0]]   # metadata, denylist, filters, /cluster-members
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", MODELS[0])
if DEFAULT_MODEL not in engines:
    DEFAULT_MODEL = MODELS[0]
_load_lock = __import__("threading").Lock()
app.include_router(accounts.router)

# OpenAI CLIP served by another Glane (the v0.2 site) instead of loading it here:
# CLIP_REMOTE_URL="https://glane.heretique.fr" with GLANE_MODELS="mistral".
# Both indexes number the works the same way (faiss_id), so ids sent and received match.
CLIP_REMOTE_URL = os.environ.get("CLIP_REMOTE_URL", "").rstrip("/")
REMOTE_TIMEOUT = 60   # s: an image upload on a busy server can take a while


def load_engines():
    """Load the first engine, then the others. A model that fails to load is only
    unavailable (its searches fall back to the default); the first one must load."""
    for name, engine in engines.items():
        if engine.index is not None:
            continue
        try:
            engine.load(shared=None if engine is search_engine else search_engine)
        except Exception as e:
            engine.load_error = str(e)
            print(f"ERROR loading search engine {name}: {e}")
            if engine is search_engine:
                raise


def ensure_loaded():
    """Load the search engines lazily on first request."""
    if search_engine.index is not None:
        return
    with _load_lock:
        if search_engine.index is not None:
            return
        load_engines()


def engine_for(model: Optional[str]) -> VisualSearchEngine:
    """Requested model if it is loaded, else the default one, else the first one."""
    for name in (model, DEFAULT_MODEL):
        engine = engines.get(name or "")
        if engine is not None and engine.index is not None:
            return engine
    return search_engine


IMAGE_BASE_URL = os.environ.get("IMAGE_BASE_URL", "").rstrip("/")


def add_image_urls(item: dict) -> None:
    """thumb_url for the grid, image_url for the full page, original_url as a fallback.
    With IMAGE_BASE_URL set, both come from the mirror built by scripts/mirror_images.py."""
    if ENV == "production":
        original = item.get("ImageURL") or ""
    else:
        original = f"/images/{item.get('filename', '')}"   # local: served via FastAPI static mount
    fid = item.get("faiss_id")
    if IMAGE_BASE_URL and fid is not None:
        item["thumb_url"] = f"{IMAGE_BASE_URL}/t/{int(fid)}.webp"
        item["image_url"] = f"{IMAGE_BASE_URL}/h/{int(fid)}.webp"
    else:
        item["thumb_url"] = item["image_url"] = original
    item["original_url"] = original


def _encode_b64_image(engine: VisualSearchEngine, b64: str) -> np.ndarray:
    """Encode an uploaded image with the engine's model → normalised (1, D) float32."""
    img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    return engine.encode_image(img)


def _indexed_embedding(engine: VisualSearchEngine, faiss_id: int) -> np.ndarray:
    """Stored vector of an already-indexed image → normalised (1, D) float32.
    Avoids re-downloading the image, which the browser often can't (no CORS)."""
    return engine.indexed_embedding(faiss_id)


# API Models
class SearchRequest(BaseModel):
    model: Optional[str] = None  # "clip" | "mistral"; default model when absent or not loaded
    query: str = ""          # may be empty when searching by image only
    page_size: Optional[int] = 20   # results per page
    offset: Optional[int] = 0       # pagination offset within pre-ranked pool
    pool_size: Optional[int] = 200  # total pool to pre-rank (shared across pages)
    diversity: Optional[float] = 0.5
    reference_image: Optional[str] = None        # single base64 image (legacy)
    reference_images: Optional[List[str]] = None # multiple base64 images
    image_weight: Optional[float] = 0.5          # blend factor: 0=text only, 1=image only
    combination_mode: Optional[str] = "purified" # how query elements are combined
    negative_images: Optional[List[str]] = None  # base64 negative images
    negative_mode: Optional[str] = "directed"    # directed | orthogonal | penalty
    reference_ids: Optional[List[int]] = None    # indexed images used as references (faiss ids)
    negative_ids: Optional[List[int]] = None     # indexed images used as negatives (faiss ids)
    periods: Optional[List[str]] = None          # filters, see app/backend/facets.py
    techniques: Optional[List[str]] = None
    tuning: Optional[dict] = None    # developer panel overrides (/dev), clamped server-side

# Routes
@app.get("/health")
def health_check():
    n = 0
    if search_engine.index:
        n = search_engine.index.ntotal
    elif search_engine.metadata_mapping:
        n = len(search_engine.metadata_mapping)
    return {
        "status": "ok",
        "env": ENV,
        "indexed": n,
        "load_error": search_engine.load_error,
        "models": {name: {"indexed": e.index.ntotal if e.index is not None else 0, "load_error": e.load_error}
                   for name, e in engines.items()},
        "default_model": DEFAULT_MODEL,
        "clip_remote": CLIP_REMOTE_URL or None,
        "tuning_base": engine_for(DEFAULT_MODEL).tuning_base(),   # developer panel notches
        "memory_mb": _memory_breakdown(),
    }


def _memory_breakdown():
    """Process memory vs Linux page cache: hosts often bill both as "memory"."""
    out = {}
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    out["process_rss"] = int(line.split()[1]) // 1024
        with open("/sys/fs/cgroup/memory.stat") as f:
            stat = dict(line.split() for line in f)
        out["container_anon"] = int(stat.get("anon", 0)) // 2**20
        out["container_file_cache"] = int(stat.get("file", 0)) // 2**20
    except (OSError, ValueError):
        pass   # not Linux / no cgroup v2 (local development)
    return out

def _remote_search(req: SearchRequest) -> dict:
    """Forward the search to the remote CLIP Glane. Its results already carry image URLs."""
    payload = req.model_dump(exclude={"model"}, exclude_none=True)
    t0 = time.time()
    try:
        resp = httpx.post(f"{CLIP_REMOTE_URL}/search", json=payload, timeout=REMOTE_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        print(f"[search/clip-remote] ERROR: {e}")
        raise HTTPException(status_code=502, detail="OpenAI CLIP search is unavailable")
    print(f"[search/clip-remote] '{req.query}' offset={req.offset} → {len(data.get('results', []))} results in {time.time() - t0:.3f}s")
    data["model"] = "clip"
    return data


@app.post("/search")
def search(req: SearchRequest):
    if req.model == "clip" and CLIP_REMOTE_URL and "clip" not in engines:
        return _remote_search(req)
    try:
        ensure_loaded()  # no-op if already loaded at startup
        t0 = time.time()
        engine = engine_for(req.model)

        b64_list = req.reference_images or ([req.reference_image] if req.reference_image else [])
        individual_image_embeddings = (
            [_encode_b64_image(engine, b) for b in b64_list]
            + [_indexed_embedding(engine, i) for i in (req.reference_ids or [])]
        )
        image_embedding = None   # averaged, used for the server-side cache key
        if individual_image_embeddings:
            avg  = np.mean(np.stack(individual_image_embeddings, axis=0), axis=0)
            norm = np.linalg.norm(avg, axis=1, keepdims=True)
            image_embedding = (avg / np.where(norm == 0, 1e-9, norm)).astype("float32")

        negative_embeddings = (
            [_encode_b64_image(engine, b) for b in (req.negative_images or [])]
            + [_indexed_embedding(engine, i) for i in (req.negative_ids or [])]
        )

        n_imgs = len(individual_image_embeddings)
        data = engine.search(
            req.query,
            pool_size=req.pool_size,
            page_size=req.page_size,
            offset=req.offset,
            diversity=req.diversity,
            image_embedding=image_embedding,
            image_weight=req.image_weight,
            combination_mode=req.combination_mode or "purified",
            individual_image_embeddings=individual_image_embeddings or None,
            negative_embeddings=negative_embeddings or None,
            negative_mode=req.negative_mode or "directed",
            periods=req.periods,
            techniques=req.techniques,
            tuning=req.tuning,
        )
        elapsed = time.time() - t0
        mode = f"text+{n_imgs}img" if n_imgs else "text"
        if req.periods or req.techniques:
            mode += f" filters={'+'.join((req.periods or []) + (req.techniques or []))}"
        print(f"[search/{engine.name}/{mode}] '{req.query}' offset={req.offset} → {len(data['results'])} results in {elapsed:.3f}s")
        for item in data["results"]:
            add_image_urls(item)
        data["model"] = engine.name   # the model that actually answered
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class ZipRequest(BaseModel):
    name: str = "collection"
    faiss_ids: List[int]


@app.post("/collection-zip")
def collection_zip(req: ZipRequest):
    """Zip a collection's images. URLs come from the index, never from the client."""
    ensure_loaded()
    items = search_engine.get_items_by_ids(req.faiss_ids[:zip_export.MAX_ITEMS])
    for item in items:
        add_image_urls(item)
    data, missing = zip_export.build_zip(items)
    filename = f"{zip_export.safe_name(req.name)}.zip"
    return Response(data, media_type="application/zip", headers={
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}",
        "X-Missing": str(missing),
    })


class ClusterRequest(BaseModel):
    faiss_ids: List[int]

@app.post("/cluster-members")
def cluster_members(req: ClusterRequest):
    """Return full metadata for a list of FAISS IDs (cluster group view)."""
    try:
        ensure_loaded()
        items = search_engine.get_items_by_ids(req.faiss_ids)
        for item in items:
            add_image_urls(item)
        return {"results": items}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Mount static files (local only)
if ENV == "local":
    if os.path.exists("data/images"):
        app.mount("/images", StaticFiles(directory="data/images"), name="images")

# Frontend (root) — always mounted
if os.path.exists("app/frontend"):
    app.mount("/", StaticFiles(directory="app/frontend", html=True), name="frontend")
