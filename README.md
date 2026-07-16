# Small Model Serving Hub

A single shared inference server that hosts several small, task-specific
models behind **one process** — instead of one server (and one idle GPU)
per model — with lazy loading, LRU eviction under a memory budget, and
cost-aware dynamic batching in front of every endpoint.

## Why this matters

Swapping a big general-purpose LLM for several small, specialized models
(an embedder, a reranker, an extractor, a small generator) only saves money
if the *serving* is efficient too. Standing up one GPU instance per model
re-creates the exact waste you were trying to escape: each instance
pre-allocates memory for its own model and sits mostly idle between
requests, and you're billed for wall-clock time regardless of utilization.
The fix isn't a smaller model, it's a serving layer that:

1. **Shares one process/GPU across many models**, loading each on first use
   instead of pre-allocating for all of them up front.
2. **Evicts the least-recently-used model** when memory is tight, instead
   of crashing or refusing new models.
3. **Batches by actual compute cost**, not by wall-clock arrival — grouping
   requests of similar size so a batch of short requests never gets padded
   up to the length of one long outlier that happened to land at the same
   time.

This repo implements exactly that architecture end to end: a registry with
LRU eviction, a cost-aware batching scheduler, a small HTTP server exposing
four model tasks, and a unified client — modeled after the shared-serving
pattern in [superlinked/sie](https://github.com/superlinked/sie).

**A deliberate substitution:** the four "models" behind the four endpoints
here are lightweight classical-ML / rule-based stand-ins (a hashing-trick
embedder, a TF-IDF reranker, a regex-based entity tagger, and a templated
generator) rather than real downloaded neural checkpoints — see
[Swapping in real models](#swapping-in-real-models) below. That keeps the
project installable and runnable in seconds with no GPU, while the
architecture around them (registry, eviction, batching, HTTP contract) is
the real thing and is exactly what you'd keep if you dropped real models
in.

## Code map

```
small-model-serving-hub/
├── serving_hub/
│   ├── server.py              # FastAPI app: /healthz /readyz /v1/models
│   │                           /v1/encode /v1/score /v1/extract /v1/generate
│   ├── registry.py             # ModelRegistry: lazy load + LRU eviction
│   │                           under a configurable memory budget
│   ├── batching.py              # CostAwareBatcher: groups requests into a
│   │                           batch by cost bucket, flushes on batch size
│   │                           or timeout
│   ├── config.py                 # loads the per-model YAML catalog in models/
│   └── adapters/
│       ├── base.py                # shared ModelAdapter interface (cost_mb,
│       │                          load(), run())
│       ├── encoder.py              # HashingEncoderAdapter -- stands in for
│       │                          sentence-transformers/all-MiniLM-L6-v2
│       ├── reranker.py              # TfidfRerankerAdapter -- stands in for
│       │                          cross-encoder/ms-marco-MiniLM-L-6-v2
│       ├── extractor.py              # HeuristicNERAdapter -- stands in for
│       │                          urchade/gliner_multi-v2.1
│       └── generator.py               # TemplateGeneratorAdapter -- stands in
│                                     for Qwen/Qwen3-0.6B (optional real
│                                     backend via ANTHROPIC_API_KEY)
├── models/                        # config-driven model catalog: one YAML
│   ├── hashing-encoder-v1.yaml     per model_id (adapter to load, cost_mb,
│   ├── tfidf-reranker-v1.yaml       what real checkpoint it stands in for)
│   ├── heuristic-ner-v1.yaml
│   └── template-generator-v1.yaml
├── client/
│   └── sdk.py                    # ServingHubClient: one object, one base_url,
│                                 four methods (encode/score/extract/generate)
├── examples/
│   └── mini_rag_pipeline.py       # embed -> rerank -> extract -> generate,
│                                 self-contained (spins the server up itself)
├── tests/
│   ├── test_adapters.py            # each adapter in isolation
│   ├── test_registry.py             # lazy load + LRU eviction behavior
│   ├── test_batching.py              # batch flushing on size/timeout/bucket
│   └── test_server.py                 # full HTTP surface via FastAPI TestClient
├── requirements.txt
└── .gitignore
```

## Architecture

```mermaid
flowchart LR
    Client["ServingHubClient\n(encode / score / extract / generate)"] -->|HTTP POST| API["FastAPI server\n/v1/encode /v1/score /v1/extract /v1/generate"]
    API --> Batcher["CostAwareBatcher\n(one per model_id)"]
    Batcher -->|"flush: batch full OR timeout"| Registry["ModelRegistry\nlazy load + LRU eviction"]
    Registry -->|cache miss: instantiate,\nevict LRU if over memory_budget_mb| Adapters
    Registry -->|cache hit: reuse loaded adapter| Adapters

    subgraph Adapters["Adapters (models/*.yaml catalog)"]
        Enc["HashingEncoderAdapter"]
        Rerank["TfidfRerankerAdapter"]
        NER["HeuristicNERAdapter"]
        Gen["TemplateGeneratorAdapter"]
    end
```

## Run it

```bash
pip install -r requirements.txt

# Start the server:
uvicorn serving_hub.server:app --port 8080

# In another terminal, hit it directly:
curl http://localhost:8080/healthz
curl -X POST http://localhost:8080/v1/encode \
  -H 'Content-Type: application/json' \
  -d '{"texts": ["Hello world"]}'

# Or use the Python client:
python -c "
from client.sdk import ServingHubClient
c = ServingHubClient('http://localhost:8080')
print(c.encode(['Hello world'])[0][:5])
"
```

Or run the full mini RAG pipeline (encode → rerank → extract → generate) as
one self-contained script that starts the server itself:

```bash
python examples/mini_rag_pipeline.py
```

Run the test suite:

```bash
pytest
```

To see the LRU eviction path in action, drop `memory_budget_mb` in
`serving_hub/server.py`'s `ModelRegistry(...)` construction below the
combined `cost_mb` of the four adapters (90 + 90 + 40 + 0 = 220) and watch
`registry.evictions` populate as you call different endpoints — `tests/test_registry.py`
exercises this directly without needing the server at all.

### Swapping in real models

Every adapter documents what real checkpoint it stands in for. To use the
real thing instead of the lightweight stand-in, replace an adapter's
`run()` body (the interface — `cost_mb`, `load()`, `run()` — stays the
same) and update its `models/*.yaml` entry:

| Task | This repo uses | Swap in |
|---|---|---|
| encode | `HashingEncoderAdapter` (scikit-learn `HashingVectorizer`) | `sentence-transformers/all-MiniLM-L6-v2` |
| score | `TfidfRerankerAdapter` (TF-IDF cosine similarity) | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| extract | `HeuristicNERAdapter` (regex/rule-based) | `urchade/gliner_multi-v2.1` (zero-shot NER) |
| generate | `TemplateGeneratorAdapter` (template, or a real API call) | any hosted LLM, or a local GPU model such as `Qwen/Qwen3-0.6B` |

`generate` already supports a real backend: set the `ANTHROPIC_API_KEY`
environment variable and it routes through the real Anthropic API instead
of returning a template string. No key is ever read from anywhere but the
environment, and none is hardcoded in this repo.

### Known limitation

`HeuristicNERAdapter` is regex/capitalization-based, so it can misclassify
all-caps acronyms (e.g. tagging "CEO" as an organization) and can produce
overlapping spans. That's expected — it's a transparent stand-in for a
real NER model, not a claim of production-grade accuracy.
