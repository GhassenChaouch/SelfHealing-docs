"""From two versions of a repo to the doc sections that may now be wrong."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from .code_parser import CodeParseError, parse_code
from .diff import diff_chunks
from .docs_parser import parse_docs
from .embeddings import Embedder
from .graph import MIN_SCORE, SCORE_PARAM, Graph, build_graph
from .models import CodeChange, CodeChunk, DocSection, Evidence, Link, Suspect
from .snapshot import Snapshot


@dataclass
class CheckResult:
    changes: list[CodeChange]
    suspects: list[Suspect]
    # Public additions that no doc section mentions.
    undocumented: list[CodeChunk]
    warnings: list[str] = field(default_factory=list)


def index(
    snapshot: Snapshot, embedder: Embedder | None = None, threshold: float = 0.75
) -> tuple[Graph, list[str]]:
    chunks, failed = _parse_all(snapshot.code)
    graph = build_graph(_flatten(chunks), _parse_sections(snapshot), embedder, threshold)
    return graph, list(failed.values())


def check(
    base: Snapshot, head: Snapshot, embedder: Embedder | None = None, threshold: float = 0.75
) -> CheckResult:
    """Compare code at `base` and `head`, and look for suspects in the docs at `head`.

    Using the docs at `head` means a PR that already updated its docs is checked as updated.
    """
    old_chunks, old_failed = _parse_all(base.code)
    new_chunks, new_failed = _parse_all(head.code)
    # Without this, a syntax error would look like every function being removed.
    failed = old_failed | new_failed
    changed_paths = {
        path
        for path in base.code.keys() | head.code.keys()
        if base.code.get(path) != head.code.get(path) and path not in failed
    }
    changes = diff_chunks(
        (c for path in changed_paths for c in old_chunks.get(path, [])),
        (c for path in changed_paths for c in new_chunks.get(path, [])),
    )
    if not changes:
        return CheckResult([], [], [], list(failed.values()))

    # Docs may mention either the old names (now stale) or the new ones, so link to both.
    sections = _parse_sections(head)
    # Embedding is slow on a CPU, so only the changed code is embedded.
    old_ids = {c.old.id for c in changes if c.old}
    new_ids = {c.new.id for c in changes if c.new}
    old_graph = build_graph(_flatten(old_chunks), sections, embedder, threshold, embed_only=old_ids)
    new_graph = build_graph(_flatten(new_chunks), sections, embedder, threshold, embed_only=new_ids)
    old_links, new_links = _links_by_chunk(old_graph), _links_by_chunk(new_graph)

    shared = _shared_name_links(changes, _flatten(old_chunks) + _flatten(new_chunks), sections)
    by_id = {s.id: s for s in sections}
    evidence: dict[str, dict[str, Evidence]] = defaultdict(dict)
    undocumented: list[CodeChunk] = []
    for change in changes:
        links = old_links.get(change.old.id, []) if change.old else []
        links = links + (new_links.get(change.new.id, []) if change.new else [])
        if not change.chunk.is_public:
            # Internal code matters only to docs that name it.
            links = [link for link in links if link.reason != "embedding"]
        links = links + shared.get(change.chunk.id, [])
        documented = any(link.reason != "embedding" for link in links)
        if change.kind == "added" and change.chunk.is_public and not documented:
            undocumented.append(change.chunk)
        for link in links:
            score = round(link.score * _relevance(change, by_id[link.section_id]), 3)
            current = evidence[link.section_id].get(change.chunk.id)
            if current is None or score > current.score:
                evidence[link.section_id][change.chunk.id] = Evidence(change, link, score)

    suspects = []
    for section_id, items in evidence.items():
        ranked = sorted(items.values(), key=lambda e: -e.score)
        suspects.append(Suspect(by_id[section_id], ranked[0].score, ranked))
    suspects.sort(key=lambda s: (-s.score, s.section.path, s.section.start_line))
    return CheckResult(changes, suspects, undocumented, list(failed.values()))


def _shared_name_links(
    changes: list[CodeChange], chunks: list[CodeChunk], sections: list[DocSection]
) -> dict[str, list[Link]]:
    """Link sections to a changed parameter or attribute by its name alone.

    The graph ignores a name like `proxies` when many functions have it. If most of those
    functions changed, though, a section about `proxies` is probably affected.
    """
    owners: dict[str, set[str]] = defaultdict(set)
    for chunk in chunks:
        for name in (*(p.name for p in chunk.params), *chunk.fields):
            owners[name].add(chunk.id)
    changed_ids = {c.id for change in changes for c in (change.old, change.new) if c}
    mentions: dict[str, set[str]] = defaultdict(set)
    for section in sections:
        for ref in section.references:
            if ref.context != "prose":
                mentions[ref.text].add(section.id)
    links: dict[str, list[Link]] = defaultdict(list)
    for change in changes:
        for name in sorted(change.names & owners.keys() & mentions.keys()):
            share = len(owners[name] & changed_ids) / len(owners[name])
            score = round(SCORE_PARAM * share, 3)
            if score >= MIN_SCORE:
                links[change.chunk.id] += [
                    Link(section_id, change.chunk.id, score, f"mentions parameter {name}")
                    for section_id in sorted(mentions[name])
                ]
    return links


def _relevance(change: CodeChange, section: DocSection) -> float:
    """How much this change matters to a section that is linked to the changed code.

    Mentioning `Client` is weak evidence when only its `proxies` parameter changed,
    unless the section mentions `proxies` too.
    """
    if change.kind in ("removed", "renamed"):
        return 1.0
    if any(d.type == "required_param_added" for d in change.details):
        return 1.0  # Every documented call is now missing an argument.
    mentioned = {r.text for r in section.references}
    mentioned |= {part for text in mentioned for part in text.split(".")}
    if change.names & mentioned:
        return 1.0
    return 0.4 if change.kind in ("behavior", "moved") else 0.25


def _parse_all(files: dict[str, str]) -> tuple[dict[str, list[CodeChunk]], dict[str, str]]:
    chunks: dict[str, list[CodeChunk]] = {}
    failed: dict[str, str] = {}
    for path, source in files.items():
        try:
            chunks[path] = parse_code(path, source)
        except CodeParseError as exc:
            failed[path] = f"skipped, could not parse {exc}"
    return chunks, failed


def _parse_sections(snapshot: Snapshot) -> list[DocSection]:
    return [s for path, text in snapshot.docs.items() for s in parse_docs(path, text)]


def _flatten(chunks: dict[str, list[CodeChunk]]) -> list[CodeChunk]:
    return [c for group in chunks.values() for c in group]


def _links_by_chunk(graph: Graph) -> dict[str, list[Link]]:
    grouped: dict[str, list[Link]] = defaultdict(list)
    for link in graph.links:
        grouped[link.chunk_id].append(link)
    return grouped
