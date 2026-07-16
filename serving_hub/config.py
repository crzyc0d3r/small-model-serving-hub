"""Loads the per-model YAML configs in models/ -- mirrors the config-driven
catalog pattern used by real multi-model serving stacks, where every model
in the catalog carries a small metadata file (which adapter to use,
approximate memory cost, what real checkpoint it stands in for) rather than
being hardcoded into the server.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def load_model_configs() -> Dict[str, Dict[str, Any]]:
    configs: Dict[str, Dict[str, Any]] = {}
    for path in sorted(MODELS_DIR.glob("*.yaml")):
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        configs[data["sie_id"]] = data
    return configs
