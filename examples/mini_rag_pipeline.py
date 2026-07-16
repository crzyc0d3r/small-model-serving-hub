"""End-to-end mini RAG pipeline: encode -> score -> extract -> generate,
exactly the four-call walkthrough the serving hub is built to support.

Spins the server up in a background thread so this script is a
self-contained, single-command demo. In a real deployment you'd instead run

    uvicorn serving_hub.server:app --port 8080

in one terminal and use only the client half of this script (everything
after `_wait_until_ready`) from another process.
"""
from __future__ import annotations

import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import uvicorn  # noqa: E402

from client.sdk import ServingHubClient  # noqa: E402
from serving_hub.server import app  # noqa: E402

HOST, PORT = "127.0.0.1", 8099


def _run_server() -> None:
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


def _wait_until_ready(base_url: str, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            urllib.request.urlopen(f"{base_url}/healthz", timeout=1)
            return
        except Exception:
            time.sleep(0.1)
    raise RuntimeError("server did not become ready in time")


def main() -> None:
    server_thread = threading.Thread(target=_run_server, daemon=True)
    server_thread.start()

    base_url = f"http://{HOST}:{PORT}"
    _wait_until_ready(base_url)
    client = ServingHubClient(base_url=base_url)

    passages = [
        "Machine learning models learn patterns from data without being explicitly programmed.",
        "The weather today is sunny with a light breeze from the northwest.",
        "Tim Cook is the CEO of Apple and has led the company since 2011.",
    ]
    query = "What is machine learning?"

    print("=== 1. encode: embedding all passages ===")
    embeddings = client.encode(passages)
    print(f"  got {len(embeddings)} embeddings of dimension {len(embeddings[0])}")

    print("\n=== 2. score: reranking passages against the query ===")
    ranked = client.score(query, passages)
    for r in ranked:
        idx = int(r["item_id"].split("-")[1])
        print(f"  rank {r['rank']}: score={r['score']:.3f}  {passages[idx]!r}")
    top_passage = passages[int(ranked[0]["item_id"].split("-")[1])]

    print("\n=== 3. extract: pulling entities from the top passage ===")
    entities = client.extract(top_passage)
    for e in entities:
        print(f"  {e['label']}: {e['text']!r} (score={e['score']:.2f})")

    print("\n=== 4. generate: answering using the top passage as context ===")
    answer = client.generate(f"Context: {top_passage}\n\nQuestion: {query}\nAnswer:")
    print(f"  {answer['text']!r}  (backend={answer['usage']['backend']})")


if __name__ == "__main__":
    main()
