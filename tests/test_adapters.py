import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from serving_hub.adapters.encoder import HashingEncoderAdapter
from serving_hub.adapters.extractor import HeuristicNERAdapter
from serving_hub.adapters.generator import TemplateGeneratorAdapter
from serving_hub.adapters.reranker import TfidfRerankerAdapter


def test_encoder_produces_fixed_length_vectors():
    adapter = HashingEncoderAdapter(n_features=64)
    vectors = adapter.run(texts=["hello world", "a different sentence entirely"])
    assert len(vectors) == 2
    assert all(len(v) == 64 for v in vectors)


def test_reranker_ranks_more_relevant_candidate_higher():
    adapter = TfidfRerankerAdapter()
    scores = adapter.run(
        query="What is machine learning?",
        candidates=["Machine learning is a field of AI.", "The weather is sunny today."],
    )
    assert scores[0]["item_id"] == "item-0"
    assert scores[0]["rank"] == 0


def test_extractor_finds_email_and_money():
    adapter = HeuristicNERAdapter()
    entities = adapter.run(
        text="Contact ada@example.com to pay $500 by 2024-01-01.",
        labels=["email", "money", "date"],
    )
    labels_found = {e["label"] for e in entities}
    assert "email" in labels_found
    assert "money" in labels_found
    assert "date" in labels_found


def test_generator_defaults_to_template_without_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    adapter = TemplateGeneratorAdapter()
    result = adapter.run(prompt="hello")
    assert result["usage"]["backend"] == "template-stub"
