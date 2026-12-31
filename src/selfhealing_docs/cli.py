"""Command line entry point."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .embeddings import LocalEmbedder
from .models import LIKELY_SCORE
from .pipeline import CheckResult, check, index
from .snapshot import Config, GitError, merge_base, read_snapshot, repo_root

STATE_DIR = ".selfhealing"


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # Windows consoles may lack some characters.
    args = _parser().parse_args(argv)
    try:
        return args.run(args)
    except (GitError, ValueError, TypeError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="selfhealing-docs", description=__doc__)
    commands = parser.add_subparsers(required=True, metavar="command")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=Path, default=Path("."), help="repository to read")
    common.add_argument(
        "--embeddings", action="store_true", help="also link by meaning, using a local model"
    )

    index_cmd = commands.add_parser(
        "index", parents=[common], help="write the code-to-docs graph as JSON"
    )
    index_cmd.add_argument("--output", type=Path, help=f"default: {STATE_DIR}/graph.json")
    index_cmd.set_defaults(run=_run_index)

    check_cmd = commands.add_parser(
        "check", parents=[common], help="list doc sections that a code change may affect"
    )
    check_cmd.add_argument("--base", required=True, help="git ref the change started from")
    check_cmd.add_argument("--head", help="git ref with the change (default: working tree)")
    check_cmd.add_argument("--json", type=Path, dest="json_path", help="also write a JSON report")
    check_cmd.add_argument("--all", action="store_true", help="also print unlikely sections")
    check_cmd.set_defaults(run=_run_check)
    return parser


def _embedder(args: argparse.Namespace, root: Path) -> LocalEmbedder | None:
    return (
        LocalEmbedder(cache_path=root / STATE_DIR / "embeddings.npz") if args.embeddings else None
    )


def _run_index(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    config = Config.load(root)
    graph, warnings = index(
        read_snapshot(root, config), _embedder(args, root), config.similarity_threshold
    )
    output = args.output or root / STATE_DIR / "graph.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(graph.to_json(), encoding="utf-8")
    _print_warnings(warnings)
    linked = len({link.section_id for link in graph.links})
    print(f"{len(graph.chunks)} code chunks, {len(graph.sections)} doc sections")
    print(f"{len(graph.links)} links; {linked} sections are linked to code")
    print(f"Wrote {output}")
    return 0


def _run_check(args: argparse.Namespace) -> int:
    root = repo_root(args.root.resolve())
    if root is None:
        raise GitError(f"{args.root} is not inside a git repository")
    config = Config.load(root)
    base = merge_base(root, args.base, args.head)
    result = check(
        read_snapshot(root, config, base),
        read_snapshot(root, config, args.head),
        _embedder(args, root),
        config.similarity_threshold,
    )
    _print_warnings(result.warnings)
    _print_result(result, show_all=args.all)
    if args.json_path:
        args.json_path.parent.mkdir(parents=True, exist_ok=True)
        args.json_path.write_text(
            json.dumps(report(result), indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return 0


def _print_warnings(warnings: list[str]) -> None:
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)


def _print_result(result: CheckResult, show_all: bool) -> None:
    kinds = Counter(c.kind for c in result.changes)
    summary = ", ".join(f"{n} {kind}" for kind, n in sorted(kinds.items())) or "none"
    print(f"Meaningful code changes: {summary}")
    likely = [s for s in result.suspects if s.is_likely]
    unlikely = len(result.suspects) - len(likely)
    hint = "" if show_all or not unlikely else " (use --all to list them)"
    print(f"Doc sections likely affected: {len(likely)}, unlikely: {unlikely}{hint}")
    for suspect in result.suspects if show_all else likely:
        section = suspect.section
        print(f"\n{section.path}:{section.start_line}  {section.title}  [{suspect.score:.2f}]")
        for item in suspect.evidence:
            if not show_all and item.score < LIKELY_SCORE:
                continue
            change, link = item.change, item.link
            details = "; ".join(map(str, change.details))
            print(f"  - {change.chunk.qualname}: {details}  ({link.reason})")
    if result.undocumented:
        print(f"\nNew public code that no doc mentions: {len(result.undocumented)}")
        for chunk in result.undocumented:
            print(f"  - {chunk.id}")


def report(result: CheckResult) -> dict:
    """The JSON report. Later phases read the old and new source from here."""
    return {
        "version": 1,
        "changes": [
            {
                "id": c.chunk.id,
                "kind": c.kind,
                "public": c.chunk.is_public,
                "details": [asdict(d) for d in c.details],
                "old_source": c.old.source if c.old else None,
                "new_source": c.new.source if c.new else None,
            }
            for c in result.changes
        ],
        "suspects": [
            {
                "section": asdict(s.section),
                "score": s.score,
                "likely": s.is_likely,
                "evidence": [
                    {"change": e.change.chunk.id, "score": e.score, "reason": e.link.reason}
                    for e in s.evidence
                ],
            }
            for s in result.suspects
        ],
        "undocumented": [c.id for c in result.undocumented],
        "warnings": result.warnings,
    }
