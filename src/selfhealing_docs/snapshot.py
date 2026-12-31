"""Read the Python and Markdown files of a repo at a git ref or on disk."""

from __future__ import annotations

import os
import re
import subprocess
import tomllib
from dataclasses import dataclass, field, fields
from functools import cache
from pathlib import Path

CONFIG_FILE = ".selfhealing-docs.toml"
SKIPPED_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".tox", "site-packages"}


class GitError(RuntimeError):
    pass


@dataclass
class Config:
    code: list[str] = field(default_factory=lambda: ["**/*.py"])
    docs: list[str] = field(default_factory=lambda: ["**/*.md"])
    exclude: list[str] = field(
        default_factory=lambda: [
            "**/tests/**",
            "**/test/**",
            "**/test_*.py",
            "**/*_test.py",
            "**/conftest.py",
            # These describe past versions, so old names in them are correct.
            "**/CHANGELOG*",
            "**/CHANGES*",
            "**/HISTORY*",
            "**/release-notes*",
            "**/LICENSE*",
            ".github/ISSUE_TEMPLATE/**",
        ]
    )
    similarity_threshold: float = 0.75

    @classmethod
    def load(cls, root: Path) -> Config:
        path = root / CONFIG_FILE
        if not path.exists():
            return cls()
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"{CONFIG_FILE}: unknown setting(s): {', '.join(sorted(unknown))}")
        return cls(**data)

    def is_code(self, path: str) -> bool:
        return self._included(path, self.code)

    def is_docs(self, path: str) -> bool:
        return self._included(path, self.docs)

    def _included(self, path: str, patterns: list[str]) -> bool:
        if SKIPPED_DIRS.intersection(path.split("/")[:-1]):
            return False
        return _matches(path, patterns) and not _matches(path, self.exclude)


def _matches(path: str, patterns: list[str]) -> bool:
    return any(_glob(p).fullmatch(path) for p in patterns)


@cache
def _glob(pattern: str) -> re.Pattern[str]:
    parts = re.split(r"(\*\*/|\*\*|\*|\?)", pattern)
    special = {"**/": "(?:.*/)?", "**": ".*", "*": "[^/]*", "?": "[^/]"}
    return re.compile("".join(special.get(p, re.escape(p)) for p in parts), re.DOTALL)


@dataclass
class Snapshot:
    """File contents by repo-relative path with forward slashes."""

    code: dict[str, str]
    docs: dict[str, str]


def read_snapshot(root: Path, config: Config, ref: str | None = None) -> Snapshot:
    """Read files at `ref`, or the working tree when `ref` is None."""
    paths = _list_files(root, ref)
    code = [p for p in paths if config.is_code(p)]
    docs = [p for p in paths if config.is_docs(p)]
    if ref is None:
        contents = {}
        for path in {*code, *docs}:
            file = root / path
            if file.is_file():  # Deleted files are still listed by git.
                contents[path] = _decode(file.read_bytes())
    else:
        contents = _read_blobs(root, ref, [*code, *docs])
    return Snapshot(
        code={p: contents[p] for p in code if p in contents},
        docs={p: contents[p] for p in docs if p in contents},
    )


def repo_root(path: Path) -> Path | None:
    try:
        return Path(_git(path, "rev-parse", "--show-toplevel").decode().strip())
    except GitError:
        return None


def merge_base(root: Path, base: str, head: str | None) -> str:
    """Where the branch started, so later commits on `base` are not counted as changes."""
    return _git(root, "merge-base", base, head or "HEAD").decode().strip()


def _list_files(root: Path, ref: str | None) -> list[str]:
    if ref is not None:
        output = _git(root, "ls-tree", "-r", "-z", "--name-only", "--end-of-options", ref)
    elif repo_root(root) is not None:
        output = _git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    else:
        found = []
        for directory, subdirs, files in os.walk(root):
            subdirs[:] = sorted(d for d in subdirs if d not in SKIPPED_DIRS)
            relative = Path(directory).relative_to(root)
            found += [(relative / f).as_posix() for f in sorted(files)]
        return found
    return sorted({p.decode("utf-8", "replace") for p in output.split(b"\0") if p})


def _read_blobs(root: Path, ref: str, paths: list[str]) -> dict[str, str]:
    """Read many files with one git process; one process per file is slow on Windows."""
    paths = [p for p in dict.fromkeys(paths) if "\n" not in p]
    if not paths:
        return {}
    request = "".join(f"{ref}:{p}\n" for p in paths).encode()
    output = _git(root, "cat-file", "--batch", stdin=request)
    contents: dict[str, str] = {}
    position = 0
    for path in paths:
        header_end = output.index(b"\n", position)
        header = output[position:header_end].split()
        position = header_end + 1
        if header[-1] == b"missing":
            continue
        size = int(header[-1])
        if header[-2] == b"blob":
            contents[path] = _decode(output[position : position + size])
        position += size + 1
    return contents


def _decode(data: bytes) -> str:
    return data.decode("utf-8", "replace").replace("\r\n", "\n")


def _git(cwd: Path, *args: str, stdin: bytes | None = None) -> bytes:
    if stdin is None:
        source = {"stdin": subprocess.DEVNULL}
    else:
        source = {"input": stdin}
    try:
        result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, check=False, **source)
    except FileNotFoundError as exc:
        raise GitError("git is not installed or not on PATH") from exc
    if result.returncode:
        message = result.stderr.decode("utf-8", "replace").strip()
        raise GitError(f"git {args[0]} failed: {message}")
    return result.stdout
