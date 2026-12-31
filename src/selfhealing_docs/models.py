"""Data types shared by every stage of the pipeline."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Param:
    name: str
    kind: str  # "positional", "keyword", "var_positional" or "var_keyword"
    default: str | None = None
    annotation: str | None = None


@dataclass
class CodeChunk:
    """One documentable unit of code, identified by `path::qualname`."""

    id: str
    kind: str  # function, method, class, config, endpoint, cli_command, constant, module
    name: str
    qualname: str
    path: str
    start_line: int
    end_line: int
    signature: str
    source: str
    docstring: str = ""
    params: list[Param] = field(default_factory=list)
    returns: str | None = None
    decorators: list[str] = field(default_factory=list)
    # Class attributes, name -> "annotation = default".
    fields: dict[str, str] = field(default_factory=dict)
    # Other exact strings docs may use for this chunk: routes, CLI flags, env vars.
    aliases: list[str] = field(default_factory=list)
    # Hash of behaviour only: ignores comments, formatting, docstrings and local names.
    body_hash: str = ""

    @property
    def parent(self) -> str:
        return self.qualname.rpartition(".")[0]

    @property
    def is_public(self) -> bool:
        parts = self.qualname.split(".")
        return not any(p.startswith("_") and not _is_dunder(p) for p in parts)


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


@dataclass(frozen=True)
class Reference:
    """A code-looking token found in a doc section."""

    text: str
    context: str  # "inline", "fence" or "prose"


@dataclass
class DocSection:
    """The text under one heading, up to the next heading of any level."""

    id: str
    path: str
    heading_path: list[str]
    level: int
    start_line: int
    end_line: int
    content: str
    references: list[Reference] = field(default_factory=list)

    @property
    def title(self) -> str:
        return " > ".join(self.heading_path) or "(intro)"


@dataclass
class Link:
    section_id: str
    chunk_id: str
    score: float
    reason: str


@dataclass
class ChangeDetail:
    type: str  # e.g. "param_renamed", "default_changed", "body_changed"
    subject: str = ""
    old: str | None = None
    new: str | None = None

    def __str__(self) -> str:
        label = self.type.replace("_", " ")
        subject = f" {self.subject}" if self.subject else ""
        if self.old is not None and self.new is not None:
            return f"{label}{subject}: {self.old} -> {self.new}"
        value = self.new if self.new is not None else self.old
        return f"{label}{subject}: {value}" if value is not None else f"{label}{subject}"


@dataclass
class CodeChange:
    kind: str  # added, removed, renamed, moved, signature, behavior
    old: CodeChunk | None
    new: CodeChunk | None
    details: list[ChangeDetail] = field(default_factory=list)

    @property
    def names(self) -> set[str]:
        """The parameters, attributes, flags and routes that changed."""
        renamed = {d.old for d in self.details if d.type == "param_renamed" and d.old}
        return renamed | {d.subject for d in self.details if d.subject} | self._touched_names()

    def _touched_names(self) -> set[str]:
        """Parameters and attributes that appear on the edited lines of the body."""
        if self.old is None or self.new is None:
            return set()
        known = {p.name for c in (self.old, self.new) for p in c.params}
        known |= self.old.fields.keys() | self.new.fields.keys()
        lines = difflib.unified_diff(
            self.old.source.split("\n"), self.new.source.split("\n"), n=0, lineterm=""
        )
        edited = " ".join(
            line[1:].partition("#")[0] for line in lines if line[:3] not in ("---", "+++", "@@ ")
        )
        return known.intersection(re.findall(r"\w+", edited))

    @property
    def chunk(self) -> CodeChunk:
        chunk = self.new or self.old
        assert chunk is not None
        return chunk


@dataclass
class Evidence:
    change: CodeChange
    link: Link
    score: float


# Reached when the section names the code that changed and the detail that changed.
LIKELY_SCORE = 0.45


@dataclass
class Suspect:
    """A doc section that may be stale, with the changes that put it under suspicion."""

    section: DocSection
    # How likely the section is stale, from 0 to 1. Used to spend LLM calls well.
    score: float
    evidence: list[Evidence]

    @property
    def is_likely(self) -> bool:
        return self.score >= LIKELY_SCORE
