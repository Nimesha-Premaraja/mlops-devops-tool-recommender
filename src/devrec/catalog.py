"""Loading the tool catalog and evaluation data."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import yaml

DATA_DIR = resources.files("devrec") / "data"
DEFAULT_CATALOG = DATA_DIR / "tools.yaml"
DEFAULT_EVAL = DATA_DIR / "eval.yaml"

REQUIRED_FIELDS = {"name", "category", "description", "keywords", "open_source"}


@dataclass
class Tool:
    name: str
    category: str
    description: str
    keywords: list[str] = field(default_factory=list)
    open_source: bool = True

    def document(self) -> str:
        """Text the model indexes. Name and keywords are repeated to weight them higher."""
        kw = " ".join(self.keywords)
        return f"{self.name} {self.name} {self.category} {self.description} {kw} {kw}"


def _read_yaml(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or []
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a YAML list")
    return data


def load_catalog(path=DEFAULT_CATALOG) -> list[Tool]:
    tools = []
    seen = set()
    for i, row in enumerate(_read_yaml(path)):
        missing = REQUIRED_FIELDS - row.keys()
        if missing:
            raise ValueError(f"Tool #{i + 1} in {path} is missing fields: {sorted(missing)}")
        if row["name"] in seen:
            raise ValueError(f"Duplicate tool name in catalog: {row['name']}")
        seen.add(row["name"])
        tools.append(Tool(**{k: row[k] for k in REQUIRED_FIELDS}))
    return tools


def load_eval(path=DEFAULT_EVAL) -> list[dict]:
    return _read_yaml(path)


def file_hash(path) -> str:
    """Short content hash, used to record which data version a model was built from."""
    return hashlib.sha256(Path(str(path)).read_bytes()).hexdigest()[:12]
