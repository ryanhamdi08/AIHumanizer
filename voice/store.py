"""Per-person store on disk (default ~/.voice/people/<person>/).

Plain JSON/JSONL plus a numpy embedding matrix: easy to inspect, nothing to run.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from voice.config import get_settings
from voice.schema import Chunk, Document, ParallelPair, PreferencePair, StyleProfile


class PersonStore:
    def __init__(self, person: str, root: Path | None = None):
        self.person = person
        self.dir = (root / person) if root else get_settings().person_dir(person)
        self.dir.mkdir(parents=True, exist_ok=True)

    # paths
    @property
    def docs_path(self) -> Path:
        return self.dir / "documents.jsonl"

    @property
    def holdout_path(self) -> Path:
        return self.dir / "holdout.json"

    @property
    def chunks_path(self) -> Path:
        return self.dir / "chunks.jsonl"

    @property
    def profile_path(self) -> Path:
        return self.dir / "profile.json"

    @property
    def pairs_path(self) -> Path:
        return self.dir / "parallel_pairs.jsonl"

    @property
    def prefs_path(self) -> Path:
        return self.dir / "preferences.jsonl"

    def emb_path(self, name: str) -> Path:
        return self.dir / f"emb_{name}.npy"

    # documents
    def load_documents(self) -> list[Document]:
        return _read_jsonl(self.docs_path, Document)

    def save_documents(self, docs: list[Document]) -> None:
        _write_jsonl(self.docs_path, docs)

    def add_documents(self, new: list[Document]) -> list[Document]:
        """Add or replace documents by id."""
        by_id = {d.id: d for d in self.load_documents()}
        for d in new:
            by_id[d.id] = d
        docs = list(by_id.values())
        self.save_documents(docs)
        return docs

    def holdout_ids(self) -> set[str]:
        if not self.holdout_path.exists():
            return set()
        return set(json.loads(self.holdout_path.read_text()))

    def save_holdout_ids(self, ids: list[str]) -> None:
        self.holdout_path.write_text(json.dumps(sorted(ids)))

    # settings remembered between commands (e.g. whether `voice profile` held out documents)
    def load_meta(self) -> dict:
        p = self.dir / "meta.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def save_meta(self, **kw) -> None:
        meta = self.load_meta() | kw
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=1))

    # chunks + embeddings
    def load_chunks(self) -> list[Chunk]:
        return _read_jsonl(self.chunks_path, Chunk)

    def save_chunks(self, chunks: list[Chunk]) -> None:
        _write_jsonl(self.chunks_path, chunks)

    def save_embeddings(self, name: str, emb: np.ndarray) -> None:
        np.save(self.emb_path(name), emb.astype(np.float32))

    def load_embeddings(self, name: str) -> np.ndarray | None:
        p = self.emb_path(name)
        return np.load(p) if p.exists() else None

    # profile
    def save_profile(self, profile: StyleProfile) -> None:
        self.profile_path.write_text(profile.model_dump_json(indent=1))

    def load_profile(self) -> StyleProfile:
        if not self.profile_path.exists():
            raise FileNotFoundError(f"No profile for '{self.person}'. Run `voice profile {self.person}` first.")
        return StyleProfile.model_validate_json(self.profile_path.read_text())

    # trainer / feedback data
    def add_pair(self, pair: ParallelPair) -> None:
        with self.pairs_path.open("a") as f:
            f.write(pair.model_dump_json() + "\n")

    def load_pairs(self) -> list[ParallelPair]:
        return _read_jsonl(self.pairs_path, ParallelPair)

    def load_preferences(self) -> list[PreferencePair]:
        return _read_jsonl(self.prefs_path, PreferencePair)

    def add_preference(self, pref: PreferencePair) -> None:
        with self.prefs_path.open("a") as f:
            f.write(pref.model_dump_json() + "\n")


def _read_jsonl(path: Path, model):
    if not path.exists():
        return []
    return [model.model_validate_json(line) for line in path.read_text().splitlines() if line.strip()]


def _write_jsonl(path: Path, items) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(i.model_dump_json() + "\n" for i in items))
    tmp.replace(path)
