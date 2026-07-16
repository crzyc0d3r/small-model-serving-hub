"""Lightweight stand-in for a learned zero-shot NER model (e.g.
urchade/gliner_multi-v2.1).

Real NER models generalize far beyond what regexes can do. This adapter
uses a handful of classical rule-based heuristics -- capitalization runs,
organization suffixes, and a few regexes for emails/dates/money -- which is
how NER was commonly done before neural taggers existed. No model
download, runs instantly. Swap in GLiNER / spaCy / a transformer NER model
by replacing this file's `run()` body; the {text, label, score, start, end}
contract stays the same.

Known limitation (documented, not hidden): plain capitalization heuristics
cannot reliably tell an all-caps acronym like "CEO" from an organization,
and can double-tag overlapping spans. A real model wouldn't make this
mistake -- that gap is exactly why this file is a *demo* stand-in, not a
production NER system.
"""
from __future__ import annotations

import re

from .base import ModelAdapter

_ORG_SUFFIXES = {"Inc", "Inc.", "Corp", "Corp.", "LLC", "Ltd", "Ltd.", "Co", "Co."}
_CAP_RUN = re.compile(r"\b([A-Z][a-zA-Z.]*(?:\s+[A-Z][a-zA-Z.]*)*)\b")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_MONEY = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?")
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b")

_DEFAULT_LABELS = ["person", "organization", "email", "date", "money"]


class HeuristicNERAdapter(ModelAdapter):
    cost_mb = 40.0  # ~matches the real gliner checkpoint size this stands in for

    def load(self) -> None:
        return  # stateless: pure regex/rule matching, nothing to fit or load

    def run(self, *, text: str, labels: list[str] | None = None) -> list[dict]:
        self.ensure_loaded()
        labels = labels or _DEFAULT_LABELS
        entities: list[dict] = []

        if "email" in labels:
            entities += [self._entity(m, "email", 0.99) for m in _EMAIL.finditer(text)]
        if "date" in labels:
            entities += [self._entity(m, "date", 0.90) for m in _DATE.finditer(text)]
        if "money" in labels:
            entities += [self._entity(m, "money", 0.95) for m in _MONEY.finditer(text)]
        if "organization" in labels:
            for m in _CAP_RUN.finditer(text):
                trailing = m.group(1).split()[-1]
                is_suffixed_org = trailing in _ORG_SUFFIXES
                is_acronym = m.group(1).isupper() and len(m.group(1)) > 1
                if is_suffixed_org or is_acronym:
                    entities.append(self._entity(m, "organization", 0.75))
        if "person" in labels:
            for m in _CAP_RUN.finditer(text):
                words = m.group(1).split()
                looks_like_org = any(w in _ORG_SUFFIXES for w in words) or m.group(1).isupper()
                if len(words) >= 2 and not looks_like_org:
                    entities.append(self._entity(m, "person", 0.70))

        entities.sort(key=lambda e: e["start"])
        return entities

    @staticmethod
    def _entity(match: "re.Match[str]", label: str, confidence: float) -> dict:
        return {
            "text": match.group(0),
            "label": label,
            "score": confidence,
            "start": match.start(),
            "end": match.end(),
        }
