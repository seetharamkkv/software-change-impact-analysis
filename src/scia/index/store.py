"""On-disk incremental index store (Parquet + JSON meta)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd


@dataclass
class IndexMeta:
    repo_path: str
    generation: int = 0
    tree_checksum: str = ""
    n_entities: int = 0
    n_edges: int = 0
    file_checksums: dict[str, str] = field(default_factory=dict)
    history_commits: int = 0


@dataclass
class IndexStore:
    root: Path
    meta: IndexMeta
    entities: pd.DataFrame
    edges: pd.DataFrame

    @property
    def generation(self) -> int:
        return self.meta.generation

    def paths(self) -> dict[str, Path]:
        return {
            "root": self.root,
            "entities": self.root / "entities.parquet",
            "edges": self.root / "edges.parquet",
            "meta": self.root / "index_meta.json",
            "history": self.root / "history.json",
        }

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.entities.to_parquet(self.paths()["entities"], index=False)
        self.edges.to_parquet(self.paths()["edges"], index=False)
        self.paths()["meta"].write_text(
            json.dumps(asdict(self.meta), indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, root: Path) -> IndexStore:
        root = Path(root)
        meta_raw = json.loads((root / "index_meta.json").read_text(encoding="utf-8"))
        meta = IndexMeta(**meta_raw)
        entities = pd.read_parquet(root / "entities.parquet")
        edges = pd.read_parquet(root / "edges.parquet")
        return cls(root=root, meta=meta, entities=entities, edges=edges)
