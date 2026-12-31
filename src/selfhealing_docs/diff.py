"""Compare two versions of the code by meaning rather than by line."""

from __future__ import annotations

from collections.abc import Iterable

from .models import ChangeDetail, CodeChange, CodeChunk, Param

# Bodies this short match by accident, so they are no evidence of a rename.
_MIN_RENAME_SOURCE = 60


def diff_chunks(old: Iterable[CodeChunk], new: Iterable[CodeChunk]) -> list[CodeChange]:
    """Changes that could affect docs.

    Comments, formatting, docstrings and local variable names never produce a change.
    """
    old_map = {c.id: c for c in old}
    new_map = {c.id: c for c in new}
    changes: list[CodeChange] = []

    for chunk_id in old_map.keys() & new_map.keys():
        before, after = old_map[chunk_id], new_map[chunk_id]
        details = _compare(before, after)
        if details:
            only_body = all(d.type == "body_changed" for d in details)
            changes.append(
                CodeChange("behavior" if only_body else "signature", before, after, details)
            )

    removed = [c for i, c in old_map.items() if i not in new_map]
    added = [c for i, c in new_map.items() if i not in old_map]
    for before, after in _match_renames(removed, added):
        removed.remove(before)
        added.remove(after)
        if before.qualname == after.qualname:
            kind, detail = "moved", ChangeDetail("moved", "", before.path, after.path)
        else:
            kind = "renamed"
            detail = ChangeDetail("renamed", "", before.qualname, after.qualname)
        changes.append(CodeChange(kind, before, after, [detail, *_compare(before, after)]))
    changes += [
        CodeChange("removed", c, None, [ChangeDetail("removed", c.qualname)]) for c in removed
    ]
    changes += [CodeChange("added", None, c, [ChangeDetail("added", c.qualname)]) for c in added]
    return sorted(changes, key=lambda c: (c.chunk.path, c.chunk.start_line, c.chunk.id))


def _match_renames(
    removed: list[CodeChunk], added: list[CodeChunk]
) -> list[tuple[CodeChunk, CodeChunk]]:
    scored = []
    for before in removed:
        for after in added:
            score = _rename_score(before, after)
            if score:
                scored.append((score, before.id, after.id, before, after))
    pairs = []
    used: set[str] = set()
    for _, before_id, after_id, before, after in sorted(scored, key=lambda s: (-s[0], s[1], s[2])):
        if f"-{before_id}" not in used and f"+{after_id}" not in used:
            used |= {f"-{before_id}", f"+{after_id}"}
            pairs.append((before, after))
    return pairs


def _rename_score(before: CodeChunk, after: CodeChunk) -> int:
    if before.kind != after.kind or before.kind == "module":
        return 0
    same_body = before.body_hash == after.body_hash
    if before.qualname == after.qualname:
        return 4 if same_body else 3
    if not same_body:
        return 0
    if before.kind in ("class", "config"):
        # Classes without attributes all look alike, so compare their public methods too.
        same_shape = before.source.partition("\n")[2] == after.source.partition("\n")[2]
    elif before.kind == "constant":
        same_shape = False  # The hash includes the name, so this is never reached by a rename.
    else:
        same_shape = before.params == after.params or before.name == after.name
    if not same_shape or len(before.source) < _MIN_RENAME_SOURCE:
        return 0
    return 2 if before.path == after.path else 1


def _compare(old: CodeChunk, new: CodeChunk) -> list[ChangeDetail]:
    details = _compare_params(old.params, new.params)
    if old.returns != new.returns:
        details.append(ChangeDetail("return_type_changed", "", old.returns, new.returns))
    details += _compare_fields(old.fields, new.fields)
    if old.kind in ("class", "config"):
        old_bases, new_bases = (c.signature.partition("(")[2][:-1] for c in (old, new))
        if old_bases != new_bases:
            details.append(ChangeDetail("bases_changed", "", old_bases, new_bases))
    if old.kind == "constant" and new.kind == "constant" and old.signature != new.signature:
        details.append(ChangeDetail("value_changed", new.name, old.signature, new.signature))
    details += _compare_sets("alias", old.aliases, new.aliases)
    details += _compare_sets("decorator", old.decorators, new.decorators)
    if old.body_hash != new.body_hash and not (
        old.kind in ("class", "config", "constant") and details
    ):
        details.append(ChangeDetail("body_changed"))
    return details


def _compare_params(old: list[Param], new: list[Param]) -> list[ChangeDetail]:
    old_map = {p.name: p for p in old}
    new_map = {p.name: p for p in new}
    removed = [p for p in old if p.name not in new_map]
    added = [p for p in new if p.name not in old_map]
    details: list[ChangeDetail] = []
    for before in list(removed):
        for after in added:
            same_place = old.index(before) == new.index(after)
            same_type = (before.kind, before.default, before.annotation) == (
                after.kind,
                after.default,
                after.annotation,
            )
            if same_place and same_type:
                details.append(ChangeDetail("param_renamed", "", before.name, after.name))
                removed.remove(before)
                added.remove(after)
                break
    details += [ChangeDetail("param_removed", p.name) for p in removed]
    details += [
        ChangeDetail("param_added" if p.default or p.kind.startswith("var") else
                     "required_param_added", p.name, None, p.default)
        for p in added
    ]  # fmt: skip
    for name in (p.name for p in old if p.name in new_map):
        before, after = old_map[name], new_map[name]
        if before.default != after.default:
            old_default = before.default if before.default is not None else "(required)"
            new_default = after.default if after.default is not None else "(required)"
            details.append(ChangeDetail("default_changed", name, old_default, new_default))
        if before.annotation != after.annotation:
            details.append(ChangeDetail("type_changed", name, before.annotation, after.annotation))
        if before.kind != after.kind:
            details.append(ChangeDetail("param_kind_changed", name, before.kind, after.kind))
    common_old = [p.name for p in old if p.name in new_map and p.kind == "positional"]
    common_new = [p.name for p in new if p.name in old_map and p.kind == "positional"]
    if sorted(common_old) == sorted(common_new) and common_old != common_new:
        details.append(
            ChangeDetail("params_reordered", "", ", ".join(common_old), ", ".join(common_new))
        )
    return details


def _compare_fields(old: dict[str, str], new: dict[str, str]) -> list[ChangeDetail]:
    details = [ChangeDetail("field_removed", n, v) for n, v in old.items() if n not in new]
    details += [ChangeDetail("field_added", n, None, v) for n, v in new.items() if n not in old]
    details += [
        ChangeDetail("field_changed", n, v, new[n])
        for n, v in old.items()
        if n in new and new[n] != v
    ]
    return details


def _compare_sets(label: str, old: list[str], new: list[str]) -> list[ChangeDetail]:
    details = [ChangeDetail(f"{label}_removed", v) for v in old if v not in new]
    return details + [ChangeDetail(f"{label}_added", v) for v in new if v not in old]
