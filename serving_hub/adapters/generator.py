"""Stand-in for a small generative LLM (e.g. Qwen/Qwen3-0.6B, which needs a
GPU to be worth running).

Generation is the one task in this stack that classical ML can't
meaningfully substitute for, so this adapter is upfront about it: by
default it returns a templated, clearly-labeled non-answer built from the
prompt; set the ANTHROPIC_API_KEY environment variable to route generate()
through a real hosted model instead. No key is ever hardcoded or required.
"""
from __future__ import annotations

import json
import os
import urllib.request

from .base import ModelAdapter


class TemplateGeneratorAdapter(ModelAdapter):
    cost_mb = 0.0  # no local weights either way -- template locally, API call if configured

    def load(self) -> None:
        return

    def run(self, *, prompt: str, max_new_tokens: int = 64, temperature: float = 0.0) -> dict:
        self.ensure_loaded()
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if api_key:
            text = self._call_anthropic(prompt, max_new_tokens, api_key)
            return {"text": text, "usage": {"backend": "anthropic"}}
        return {"text": self._template_response(prompt), "usage": {"backend": "template-stub"}}

    @staticmethod
    def _template_response(prompt: str) -> str:
        # Deterministic, dependency-free stand-in: honestly labels itself
        # as a template rather than pretending to be a real model's output.
        return f"[template-response] no local/API model configured -- prompt was: {prompt[:120]!r}"

    @staticmethod
    def _call_anthropic(prompt: str, max_new_tokens: int, api_key: str) -> str:
        body = json.dumps(
            {
                "model": "claude-3-5-haiku-latest",
                "max_tokens": max_new_tokens,
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=body,
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return payload["content"][0]["text"]
