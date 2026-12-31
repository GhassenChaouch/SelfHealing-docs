"""Split Markdown into sections and collect the code names each one mentions."""

from __future__ import annotations

import re
import unicodedata

from markdown_it import MarkdownIt
from markdown_it.token import Token

from .models import DocSection, Reference

_DOTTED = r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*"
_FLAG = re.compile(r"(?<![\w-])--[a-zA-Z][\w-]*")
_ROUTE = re.compile(r"(?:\b(?:GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS) )?(?<![\w/:.])/[\w{}/.:-]+")
_ENV = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b")
_CALL = re.compile(rf"(?<![\w.])({_DOTTED})\s*\(")
_NAME = re.compile(rf"(?<![\w.])({_DOTTED})")
_KEYWORD_ARG = re.compile(r"[(,]\s*([A-Za-z_]\w*)\s*=(?!=)")
# Names that look like code even without backticks: snake_case, CamelCase or call().
_PROSE = re.compile(
    r"(?<![\w.])(?:[a-z]+(?:_[a-z0-9]+)+|(?:[A-Z][a-z0-9]+){2,}|[A-Za-z_]\w*(?=\(\)))"
)
_IMPORT = re.compile(
    r"^\s*(?:>>> )?import\s+([\w.]+)|^\s*(?:>>> )?from\s+([\w.]+)\s+import\s+(.+)", re.MULTILINE
)

_ASSIGNMENT = re.compile(r"^\s*(?:>>> )?([A-Za-z_]\w*)\s*=(?!=)", re.MULTILINE)
_DEFINITION = re.compile(r"^\s*(?:>>> )?(?:async\s+def|def|class)\s+([A-Za-z_]\w*)", re.MULTILINE)

_PYTHON_FENCES = {"python", "py", "python3", "pycon", "pyi"}
_FRONT_MATTER = re.compile(r"\A---\n.*?\n(?:---|\.\.\.)(?:\n|\Z)", re.DOTALL)

_markdown = MarkdownIt("commonmark").enable("table")


def parse_docs(path: str, text: str) -> list[DocSection]:
    text = text.replace("\r\n", "\n").lstrip("\ufeff")
    lines = text.split("\n")
    # Blank out front matter but keep its lines, so line numbers stay correct.
    body = _FRONT_MATTER.sub(lambda m: "\n" * m.group().count("\n"), text)
    tokens = _markdown.parse(body)

    # (start line, level, title) of each heading, after an implicit intro section.
    starts: list[tuple[int, int, str]] = [(0, 0, "")]
    for i, token in enumerate(tokens):
        if token.type == "heading_open" and token.level == 0 and token.map:
            starts.append((token.map[0], int(token.tag[1]), _plain(tokens[i + 1])))

    sections: list[DocSection] = []
    stack: list[tuple[int, str]] = []
    slugs: dict[str, int] = {}
    for index, (start, level, title) in enumerate(starts):
        end = starts[index + 1][0] if index + 1 < len(starts) else len(lines)
        content = "\n".join(lines[start:end]).rstrip()
        if level:
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            section_id = f"{path}#{_unique_slug(title, slugs)}"
        else:
            if not _FRONT_MATTER.sub("", content).strip():
                continue
            section_id = path
        sections.append(
            DocSection(
                id=section_id,
                path=path,
                heading_path=[t for _, t in stack] if level else [],
                level=level,
                start_line=start + 1,
                end_line=start + max(1, content.count("\n") + 1),
                content=content,
                references=_references([t for t in tokens if t.map and start <= t.map[0] < end]),
            )
        )
    return sections


def _plain(inline: Token) -> str:
    children = inline.children or []
    return "".join(t.content for t in children if t.type in ("text", "code_inline")).strip()


def _unique_slug(title: str, seen: dict[str, int]) -> str:
    """GitHub's heading anchor rules, so section ids double as links."""
    text = unicodedata.normalize("NFC", title.lower())
    slug = re.sub(r"[^\w\- ]", "", text).replace(" ", "-")
    count = seen.get(slug, 0)
    seen[slug] = count + 1
    return f"{slug}-{count}" if count else slug


def _references(tokens: list[Token]) -> list[Reference]:
    found: dict[tuple[str, str], Reference] = {}

    def add(names: list[str], context: str) -> None:
        for name in names:
            found.setdefault((name, context), Reference(name, context))

    for token in tokens:
        if token.type in ("fence", "code_block"):
            language = token.info.split()[0].lower().strip("{}.") if token.info.strip() else ""
            if language in _PYTHON_FENCES or (not language and _IMPORT.search(token.content)):
                add(_python_references(token.content), "fence")
            else:
                add(_symbols(token.content), "fence")
        elif token.type == "inline":
            for child in token.children or []:
                if child.type == "code_inline":
                    add(_inline_references(child.content), "inline")
                elif child.type == "text":
                    add(_symbols(child.content) + _PROSE.findall(child.content), "prose")
    return list(found.values())


def _symbols(text: str) -> list[str]:
    """Names that are unambiguous in any language: flags, routes and env vars."""
    routes = [r.rstrip(".:") for r in _ROUTE.findall(text)]
    return _FLAG.findall(text) + routes + _ENV.findall(text)


def _inline_references(code: str) -> list[str]:
    names = _symbols(code)
    stripped = code.strip()
    if re.fullmatch(_DOTTED, stripped):
        return [stripped, *names]
    if re.fullmatch(r"[\w-]+(?: [\w-]+)?", stripped) and "-" in stripped:
        names.append(stripped)  # A CLI command such as `sync-all`.
    names += _CALL.findall(code) + _KEYWORD_ARG.findall(code)
    assignment = re.match(r"([A-Za-z_]\w*)\s*[=:]", stripped)
    if assignment:
        names.append(assignment.group(1))
    return names


def _python_references(code: str) -> list[str]:
    """Calls, imports, keyword arguments and class names, minus third-party modules."""
    imported_modules: set[str] = set()
    names: list[str] = []
    for module, from_module, imported in _IMPORT.findall(code):
        if module:
            imported_modules.add(module)
        else:
            for item in re.findall(r"[A-Za-z_]\w*(?:\s+as\s+\w+)?", imported):
                names.append(f"{from_module}.{item.split()[0]}")
    names += _CALL.findall(code) + _KEYWORD_ARG.findall(code) + _symbols(code)
    names += _ASSIGNMENT.findall(code)
    names += [n for n in _NAME.findall(code) if n.split(".")[-1][:1].isupper()]
    # An example that defines its own `main` is not talking about ours.
    defined = set(_DEFINITION.findall(code))
    names = [n for n in names if n not in defined]
    # `module:` marks the root as a real import, so `requests.get` is not our `get`.
    return [f"module:{n}" if n.split(".")[0] in imported_modules and "." in n else n for n in names]
