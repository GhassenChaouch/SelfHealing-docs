"""Link doc sections to the code chunks they describe."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass

from .embeddings import Embedder, similar_pairs
from .models import CodeChunk, DocSection, Link, Reference

# A bare name shared by more chunks than this says nothing about which one is meant.
MAX_CANDIDATES = 5
MIN_SCORE = 0.2

SCORE_EXACT = 1.0  # qualified name, route, flag or env var
SCORE_NAME = 0.9  # bare name
SCORE_FIELD = 0.7  # class attribute
SCORE_TAIL = 0.6  # `client.connect()` where only `connect` is known
SCORE_PARAM = 0.5  # parameter name on its own


@dataclass
class Graph:
    chunks: dict[str, CodeChunk]
    sections: dict[str, DocSection]
    links: list[Link]

    def to_json(self) -> str:
        data = {
            "version": 1,
            "chunks": [asdict(c) for c in self.chunks.values()],
            "sections": [asdict(s) for s in self.sections.values()],
            "links": [asdict(link) for link in self.links],
        }
        return json.dumps(data, indent=2, ensure_ascii=False)


def build_graph(
    chunks: Iterable[CodeChunk],
    sections: Iterable[DocSection],
    embedder: Embedder | None = None,
    threshold: float = 0.75,
    top_k: int = 3,
    embed_only: set[str] | None = None,
) -> Graph:
    """Link sections to chunks. `embed_only` limits embeddings to those chunk ids."""
    chunk_map = {c.id: c for c in chunks}
    section_map = {s.id: s for s in sections}
    index = _NameIndex(chunk_map.values())
    links: list[Link] = []
    for section in section_map.values():
        links += _explicit_links(section, index)
    if embedder is not None:
        linked = {(link.section_id, link.chunk_id) for link in links}
        public = [
            c
            for c in chunk_map.values()
            if c.is_public and (embed_only is None or c.id in embed_only)
        ]
        pairs = similar_pairs(list(section_map.values()), public, embedder, threshold, top_k)
        links += [
            Link(s, c, round(score, 3), "embedding")
            for s, c, score in pairs
            if (s, c) not in linked
        ]
    return Graph(chunk_map, section_map, links)


class _NameIndex:
    def __init__(self, chunks: Iterable[CodeChunk]) -> None:
        self.exact: dict[str, list[CodeChunk]] = defaultdict(list)
        self.names: dict[str, list[CodeChunk]] = defaultdict(list)
        self.fields: dict[str, list[CodeChunk]] = defaultdict(list)
        self.params: dict[str, list[CodeChunk]] = defaultdict(list)
        self.constructors: dict[str, CodeChunk] = {}
        self.packages: set[str] = set()
        for chunk in chunks:
            for alias in chunk.aliases:
                self.exact[alias].append(chunk)
            for param in chunk.params:
                self.params[param.name].append(chunk)
            for name in chunk.fields:
                self.fields[name].append(chunk)
            if chunk.kind == "module":
                continue
            module = _module_name(chunk.path)
            self.packages.add(module.split(".")[0])
            self.exact[f"{module}.{chunk.qualname}"].append(chunk)
            if chunk.parent:
                self.exact[chunk.qualname].append(chunk)
            self.names[chunk.name].append(chunk)
            if chunk.name == "__init__":
                self.constructors[f"{chunk.path}::{chunk.parent}"] = chunk


def _module_name(path: str) -> str:
    parts = path.removesuffix(".py").split("/")
    if parts[0] in ("src", "lib") and len(parts) > 1:
        parts = parts[1:]
    if parts[-1] == "__init__" and len(parts) > 1:
        parts = parts[:-1]
    return ".".join(parts)


def _explicit_links(section: DocSection, index: _NameIndex) -> list[Link]:
    # Class names mentioned here or in the headings tell us whose `connect` is meant.
    context = {part for ref in section.references for part in ref.text.split(".")}
    context |= {word.strip("`():,") for title in section.heading_path for word in title.split()}

    best: dict[str, Link] = {}
    for ref in section.references:
        for chunk, score, reason in _resolve(ref, context, index):
            current = best.get(chunk.id)
            if score >= MIN_SCORE and (current is None or score > current.score):
                best[chunk.id] = Link(section.id, chunk.id, round(score, 3), reason)
    return list(best.values())


def _resolve(
    ref: Reference, context: set[str], index: _NameIndex
) -> list[tuple[CodeChunk, float, str]]:
    text = ref.text
    is_module_ref = text.startswith("module:")
    text = text.removeprefix("module:")

    if text in index.exact:
        return _score(index.exact[text], SCORE_EXACT, f"mentions {text}", index)

    head, _, tail = text.rpartition(".")
    if head:
        if is_module_ref and text.split(".")[0] not in index.packages:
            return []
        # `pkg.Client.connect` may be re-exported from `pkg._client`.
        last_two = ".".join(text.split(".")[-2:])
        if last_two in index.exact:
            return _score(index.exact[last_two], SCORE_EXACT, f"mentions {text}", index)
        candidates = index.names.get(tail, [])
        if text.split(".")[0] in index.packages:
            return _score(_narrow(candidates, context), SCORE_NAME, f"mentions {text}", index)
        methods = [c for c in candidates if c.parent]
        return _score(_narrow(methods, context), SCORE_TAIL, f"mentions {text}", index)

    results = _score(
        _narrow(index.names.get(text, []), context), SCORE_NAME, f"mentions {text}", index
    )
    if ref.context != "prose":
        fields = _narrow(index.fields.get(text, []), context, own_name=True)
        results += _score(fields, SCORE_FIELD, f"mentions field {text}", index)
        params = _narrow(index.params.get(text, []), context, own_name=True)
        results += _score(params, SCORE_PARAM, f"mentions parameter {text}", index)
    return results


def _narrow(chunks: list[CodeChunk], context: set[str], own_name: bool = False) -> list[CodeChunk]:
    """Prefer candidates whose class (or own name) the section also mentions."""

    def matches(chunk: CodeChunk) -> bool:
        parent = chunk.parent.rpartition(".")[2]
        return (bool(parent) and parent in context) or (own_name and chunk.name in context)

    return [c for c in chunks if matches(c)] or chunks


def _score(
    chunks: list[CodeChunk], score: float, reason: str, index: _NameIndex
) -> list[tuple[CodeChunk, float, str]]:
    if len(chunks) > MAX_CANDIDATES:
        return []
    share = score / len(chunks) if chunks else 0
    results = [(c, share, reason) for c in chunks]
    # `Client(...)` in docs describes `Client.__init__` as much as the class.
    for chunk in chunks:
        constructor = index.constructors.get(f"{chunk.path}::{chunk.qualname}")
        if constructor is not None:
            results.append((constructor, share, reason))
    return results
