"""Turn Python source into `CodeChunk`s using the standard `ast` module."""

from __future__ import annotations

import ast
import copy
import hashlib
from collections.abc import Iterator

from .models import CodeChunk, Param

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef

HTTP_METHODS = {"get", "post", "put", "patch", "delete", "head", "options", "websocket"}
CONFIG_BASES = {"BaseModel", "BaseSettings", "TypedDict", "NamedTuple"}


class CodeParseError(ValueError):
    """The file is not valid Python for this interpreter."""


def parse_code(path: str, source: str) -> list[CodeChunk]:
    source = source.replace("\r\n", "\n").lstrip("\ufeff")
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise CodeParseError(f"{path}: {exc}") from exc
    parser = _Parser(path, source)
    parser.visit_body(tree.body, prefix="", in_class=False)
    parser.add_module_chunk(tree)
    return parser.chunks


class _Parser:
    def __init__(self, path: str, source: str) -> None:
        self.path = path
        self.lines = source.split("\n")
        self.chunks: list[CodeChunk] = []
        self._ids: dict[str, int] = {}
        self._leftovers: list[ast.stmt] = []

    def visit_body(self, body: list[ast.stmt], prefix: str, in_class: bool) -> None:
        for node in body:
            if isinstance(node, FunctionNode):
                self._add_function(node, prefix, in_class)
            elif isinstance(node, ast.ClassDef):
                self._add_class(node, prefix)
            elif isinstance(node, (ast.If, ast.Try)):
                # Definitions are often guarded by version checks or optional imports.
                if not in_class and not _contains_definition(node):
                    self._leftovers.append(node)
                for child in _nested_bodies(node):
                    self.visit_body(child, prefix, in_class)
            elif not in_class:
                if isinstance(node, (ast.Assign, ast.AnnAssign)) and self._add_constant(node):
                    continue
                self._leftovers.append(node)

    def _add_function(self, node: FunctionNode, prefix: str, in_class: bool) -> None:
        decorators = [ast.unparse(d) for d in node.decorator_list]
        if any(d.split(".")[-1] == "overload" for d in decorators):
            return
        qualname = prefix + node.name
        for decorator in decorators:
            if decorator in (f"{node.name}.setter", f"{node.name}.deleter"):
                qualname += "." + decorator.rpartition(".")[2]
        routes = [r for d in node.decorator_list for r in _routes(d)]
        commands = [c for d in node.decorator_list for c in _command_names(d, node.name)]
        if routes:
            kind = "endpoint"
        elif commands:
            kind = "cli_command"
        else:
            kind = "method" if in_class else "function"
        params = _params(node.args)
        returns = ast.unparse(node.returns) if node.returns else None
        prefix_kw = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        signature = f"{prefix_kw} {node.name}({ast.unparse(node.args)})"
        if returns:
            signature += f" -> {returns}"
        self._add(
            node,
            kind=kind,
            name=node.name,
            qualname=qualname,
            signature=signature,
            source=self._source(node),
            docstring=ast.get_docstring(node) or "",
            params=params,
            returns=returns,
            decorators=decorators,
            aliases=_unique([*routes, *commands, *_external_names(node)]),
            body_hash=_body_hash(node),
        )

    def _add_class(self, node: ast.ClassDef, prefix: str) -> None:
        qualname = prefix + node.name
        decorators = [ast.unparse(d) for d in node.decorator_list]
        bases = [ast.unparse(b) for b in (*node.bases, *node.keywords)]
        fields = _class_fields(node)
        base_names = {b.split("[")[0].split(".")[-1] for b in bases}
        is_dataclass = any(d.split("(")[0].split(".")[-1] == "dataclass" for d in decorators)
        is_config = is_dataclass or bool(base_names & CONFIG_BASES)
        aliases = _external_names(node, skip_functions=True)
        if "BaseSettings" in base_names:
            env_prefix = _env_prefix(node)
            aliases += [(env_prefix + name).upper() for name in fields if name != "model_config"]
        signature = f"class {node.name}" + (f"({', '.join(bases)})" if bases else "")
        outline = _class_outline(node)
        self._add(
            node,
            kind="config" if is_config else "class",
            name=node.name,
            qualname=qualname,
            signature=signature,
            source=ast.unparse(outline),
            docstring=ast.get_docstring(node) or "",
            decorators=decorators,
            fields=fields,
            aliases=_unique(aliases),
            body_hash=_hash(ast.unparse(_without_methods(node))),
        )
        self.visit_body(node.body, prefix=qualname + ".", in_class=True)

    def _add_constant(self, node: ast.Assign | ast.AnnAssign) -> bool:
        target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
        if not isinstance(target, ast.Name) or not target.id.isupper():
            return False
        text = ast.unparse(node)
        self._add(
            node,
            kind="constant",
            name=target.id,
            qualname=target.id,
            signature=text if len(text) <= 200 else text[:200] + "...",
            source=self._source(node),
            aliases=_external_names(node),
            body_hash=_hash(text),
        )
        return True

    def add_module_chunk(self, tree: ast.Module) -> None:
        """Keep top-level statements only when they define flags or read env vars."""
        aliases = _unique([a for node in self._leftovers for a in _external_names(node)])
        if not aliases:
            return
        relevant = [n for n in self._leftovers if _external_names(n)]
        source = "\n".join(self._source(n) for n in relevant)
        self._add(
            tree.body[0],
            kind="module",
            name="<module>",
            qualname="<module>",
            signature=f"module {self.path}",
            source=source,
            docstring=ast.get_docstring(tree) or "",
            aliases=aliases,
            body_hash=_hash("\n".join(ast.unparse(n) for n in relevant)),
        )

    def _add(self, node: ast.stmt, *, qualname: str, **values) -> None:
        chunk_id = f"{self.path}::{qualname}"
        seen = self._ids.get(chunk_id, 0) + 1
        self._ids[chunk_id] = seen
        if seen > 1:
            chunk_id += f"#{seen}"
        self.chunks.append(
            CodeChunk(
                id=chunk_id,
                path=self.path,
                qualname=qualname,
                start_line=_first_line(node),
                end_line=node.end_lineno or node.lineno,
                **values,
            )
        )

    def _source(self, node: ast.stmt) -> str:
        return "\n".join(self.lines[_first_line(node) - 1 : node.end_lineno])


def _first_line(node: ast.stmt) -> int:
    decorators = getattr(node, "decorator_list", [])
    return min([node.lineno, *(d.lineno for d in decorators)])


def _nested_bodies(node: ast.If | ast.Try) -> Iterator[list[ast.stmt]]:
    yield node.body
    if isinstance(node, ast.Try):
        for handler in node.handlers:
            yield handler.body
        yield node.finalbody
    yield node.orelse


def _contains_definition(node: ast.stmt) -> bool:
    return any(isinstance(n, (*FunctionNode.__args__, ast.ClassDef)) for n in ast.walk(node))


def _params(args: ast.arguments) -> list[Param]:
    def make(arg: ast.arg, kind: str, default: ast.expr | None = None) -> Param:
        return Param(
            name=arg.arg,
            kind=kind,
            default=ast.unparse(default) if default is not None else None,
            annotation=ast.unparse(arg.annotation) if arg.annotation else None,
        )

    positional = [*args.posonlyargs, *args.args]
    defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
    params = [make(a, "positional", d) for a, d in zip(positional, defaults)]
    if params and params[0].name in ("self", "cls"):
        params = params[1:]
    if args.vararg:
        params.append(make(args.vararg, "var_positional"))
    params += [make(a, "keyword", d) for a, d in zip(args.kwonlyargs, args.kw_defaults)]
    if args.kwarg:
        params.append(make(args.kwarg, "var_keyword"))
    return params


def _class_fields(node: ast.ClassDef) -> dict[str, str]:
    fields: dict[str, str] = {}
    for item in node.body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            value = f" = {ast.unparse(item.value)}" if item.value else ""
            fields[item.target.id] = ast.unparse(item.annotation) + value
        elif isinstance(item, ast.Assign):
            for target in item.targets:
                if isinstance(target, ast.Name):
                    fields[target.id] = f"= {ast.unparse(item.value)}"
    return {k: v for k, v in fields.items() if not k.startswith("_")}


def _env_prefix(node: ast.ClassDef) -> str:
    """Read `env_prefix` from a pydantic settings class (v1 `Config` or v2 `model_config`)."""
    for child in ast.walk(node):
        if isinstance(child, ast.keyword) and child.arg == "env_prefix":
            return _string(child.value) or ""
        if isinstance(child, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "env_prefix" for t in child.targets
        ):
            return _string(child.value) or ""
    return ""


def _string(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _routes(decorator: ast.expr) -> list[str]:
    """`@app.get("/users")` -> ["/users", "GET /users"]; also Flask's `@app.route`."""
    if not isinstance(decorator, ast.Call) or not isinstance(decorator.func, ast.Attribute):
        return []
    method = decorator.func.attr
    path = _string(decorator.args[0]) if decorator.args else None
    if path is None or not path.startswith("/"):
        return []
    if method in HTTP_METHODS:
        return [path, f"{method.upper()} {path}"]
    if method in ("route", "api_route"):
        verbs = ["GET"]
        for keyword in decorator.keywords:
            if keyword.arg == "methods" and isinstance(keyword.value, (ast.List, ast.Tuple)):
                verbs = [v for v in map(_string, keyword.value.elts) if v]
        return [path, *(f"{v.upper()} {path}" for v in verbs)]
    return []


def _command_names(decorator: ast.expr, function_name: str) -> list[str]:
    """Names of click/typer commands: `@cli.command("sync")` or `@click.command()`."""
    call = decorator if isinstance(decorator, ast.Call) else None
    func = call.func if call else decorator
    if not isinstance(func, ast.Attribute) or func.attr not in ("command", "group"):
        return []
    explicit = _string(call.args[0]) if call and call.args else None
    if call and explicit is None:
        explicit = next((_string(k.value) for k in call.keywords if k.arg == "name"), None)
    return [explicit or function_name.replace("_", "-")]


def _external_names(node: ast.AST, skip_functions: bool = False) -> list[str]:
    """CLI flags and environment variables that this code defines or reads."""
    names: list[str] = []
    stack: list[ast.AST] = [node]
    while stack:
        current = stack.pop()
        if skip_functions and isinstance(current, FunctionNode):
            continue
        if isinstance(current, ast.Call):
            func = current.func
            func_name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            strings = [s for s in map(_string, current.args) if s]
            if func_name in ("add_argument", "option", "Option"):
                names += [f for s in strings for f in s.split("/") if f.startswith("--")]
            elif func_name == "getenv" or (
                func_name == "get" and ast.unparse(func).endswith("environ.get")
            ):
                names += strings[:1]
        elif isinstance(current, ast.Subscript) and ast.unparse(current.value).endswith("environ"):
            key = _string(current.slice)
            names += [key] if key else []
        stack.extend(reversed(list(ast.iter_child_nodes(current))))
    return _unique(names)


def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


# --- Hashing -----------------------------------------------------------------


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:16]


def _strip_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    if body and isinstance(body[0], ast.Expr) and _string(body[0].value) is not None:
        body = body[1:]
    return body or [ast.Pass()]


def _body_hash(node: FunctionNode) -> str:
    module = ast.Module(body=copy.deepcopy(_strip_docstring(node.body)), type_ignores=[])
    _normalize_locals(module, {a.arg for a in ast.walk(node.args) if isinstance(a, ast.arg)})
    return _hash(ast.unparse(module))


def _normalize_locals(module: ast.Module, params: set[str]) -> None:
    """Rename local variables by order of appearance, so renaming one is not a change.

    Skips any function where scoping makes a plain rename unsafe: a wrong "unchanged"
    would hide real staleness, while a wrong "changed" only costs an extra check.
    """
    nodes = list(ast.walk(module))
    unsafe = (
        *FunctionNode.__args__, ast.Lambda, ast.ClassDef, ast.Global, ast.Nonlocal,
        ast.Import, ast.ImportFrom, ast.Match,
    )  # fmt: skip
    if any(isinstance(n, unsafe) for n in nodes):
        return
    if any(isinstance(n, ast.ExceptHandler) and n.name for n in nodes):
        return
    if any(isinstance(n, ast.Name) and n.id in ("locals", "eval", "exec", "vars") for n in nodes):
        return
    stored = {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    local_names = stored - params
    mapping: dict[str, str] = {}
    for n in nodes:
        if isinstance(n, ast.Name) and n.id in local_names:
            n.id = mapping.setdefault(n.id, f"_local{len(mapping)}")


def _without_methods(node: ast.ClassDef) -> ast.ClassDef:
    """The class itself. Methods and nested classes are separate chunks."""
    clone = copy.copy(node)
    clone.body = [
        n
        for n in _strip_docstring(node.body)
        if not isinstance(n, (*FunctionNode.__args__, ast.ClassDef))
    ] or [ast.Pass()]
    return clone


def _class_outline(node: ast.ClassDef) -> ast.ClassDef:
    """The class with public method bodies replaced by `...`, for prompts and embeddings."""
    clone = copy.copy(node)
    body: list[ast.stmt] = []
    for item in node.body:
        if isinstance(item, FunctionNode):
            if item.name.startswith("_") and item.name != "__init__":
                continue
            stub = copy.copy(item)
            stub.body = [ast.Expr(ast.Constant(...))]
            body.append(stub)
        elif not isinstance(item, ast.ClassDef):
            body.append(item)
    clone.body = body or [ast.Pass()]
    return clone
