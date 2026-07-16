"""FastAPI app exposing the shared multi-model serving pattern over HTTP:
one process, several small "models" (adapters), each loaded lazily and
LRU-evicted under a shared memory budget, with cost-aware dynamic batching
in front of every endpoint.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .adapters.encoder import HashingEncoderAdapter
from .adapters.extractor import HeuristicNERAdapter
from .adapters.generator import TemplateGeneratorAdapter
from .adapters.reranker import TfidfRerankerAdapter
from .batching import CostAwareBatcher
from .config import load_model_configs
from .registry import ModelRegistry

MODEL_IDS = {
    "encode": "hashing-encoder-v1",
    "score": "tfidf-reranker-v1",
    "extract": "heuristic-ner-v1",
    "generate": "template-generator-v1",
}

registry = ModelRegistry(
    factories={
        MODEL_IDS["encode"]: HashingEncoderAdapter,
        MODEL_IDS["score"]: TfidfRerankerAdapter,
        MODEL_IDS["extract"]: HeuristicNERAdapter,
        MODEL_IDS["generate"]: TemplateGeneratorAdapter,
    },
    memory_budget_mb=200.0,  # small on purpose -- see README for the eviction demo
)


async def _encode_batch(texts_list: List[List[str]]) -> List[List[List[float]]]:
    adapter = registry.get(MODEL_IDS["encode"])
    flat = [t for texts in texts_list for t in texts]
    embeddings = adapter.run(texts=flat)
    out, i = [], 0
    for texts in texts_list:
        out.append(embeddings[i : i + len(texts)])
        i += len(texts)
    return out


async def _score_batch(requests: List[Tuple[str, List[str]]]) -> List[List[dict]]:
    adapter = registry.get(MODEL_IDS["score"])
    # Each request scored independently -- see README: fusing scores across
    # *different* requests into one tensor op would need a real batched
    # cross-encoder, which this rule-based adapter isn't.
    return [adapter.run(query=q, candidates=c) for q, c in requests]


async def _extract_batch(requests: List[Tuple[str, Optional[List[str]]]]) -> List[List[dict]]:
    adapter = registry.get(MODEL_IDS["extract"])
    return [adapter.run(text=t, labels=labels) for t, labels in requests]


async def _generate_batch(requests: List[Tuple[str, int, float]]) -> List[dict]:
    adapter = registry.get(MODEL_IDS["generate"])
    return [adapter.run(prompt=p, max_new_tokens=m, temperature=t) for p, m, t in requests]


encode_batcher = CostAwareBatcher(_encode_batch, max_batch_size=8, max_wait_seconds=0.02)
score_batcher = CostAwareBatcher(_score_batch, max_batch_size=8, max_wait_seconds=0.02)
extract_batcher = CostAwareBatcher(_extract_batch, max_batch_size=8, max_wait_seconds=0.02)
generate_batcher = CostAwareBatcher(_generate_batch, max_batch_size=4, max_wait_seconds=0.02)


app = FastAPI(title="small-model-serving-hub")


class EncodeRequest(BaseModel):
    model: str = MODEL_IDS["encode"]
    texts: List[str]


class ScoreRequest(BaseModel):
    model: str = MODEL_IDS["score"]
    query: str
    candidates: List[str]


class ExtractRequest(BaseModel):
    model: str = MODEL_IDS["extract"]
    text: str
    labels: Optional[List[str]] = None


class GenerateRequest(BaseModel):
    model: str = MODEL_IDS["generate"]
    prompt: str
    max_new_tokens: int = 64
    temperature: float = 0.0


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.get("/readyz")
def readyz() -> dict:
    return {"status": "ok", "resident_models": registry.resident_models}


@app.get("/v1/models")
def list_models() -> dict:
    return {"models": load_model_configs()}


@app.post("/v1/encode")
async def encode(req: EncodeRequest) -> dict:
    if req.model != MODEL_IDS["encode"]:
        raise HTTPException(400, f"unknown encode model {req.model!r}")
    cost = sum(len(t) for t in req.texts)
    embeddings = await encode_batcher.submit(req.texts, cost)
    return {"model": req.model, "embeddings": embeddings}


@app.post("/v1/score")
async def score(req: ScoreRequest) -> dict:
    if req.model != MODEL_IDS["score"]:
        raise HTTPException(400, f"unknown score model {req.model!r}")
    cost = len(req.query) + sum(len(c) for c in req.candidates)
    scores = await score_batcher.submit((req.query, req.candidates), cost)
    return {"model": req.model, "scores": scores}


@app.post("/v1/extract")
async def extract(req: ExtractRequest) -> dict:
    if req.model != MODEL_IDS["extract"]:
        raise HTTPException(400, f"unknown extract model {req.model!r}")
    cost = len(req.text)
    entities = await extract_batcher.submit((req.text, req.labels), cost)
    return {"model": req.model, "entities": entities}


@app.post("/v1/generate")
async def generate(req: GenerateRequest) -> dict:
    if req.model != MODEL_IDS["generate"]:
        raise HTTPException(400, f"unknown generate model {req.model!r}")
    cost = len(req.prompt)
    result = await generate_batcher.submit((req.prompt, req.max_new_tokens, req.temperature), cost)
    return {"model": req.model, **result}
