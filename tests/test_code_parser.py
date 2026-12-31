import pytest

from selfhealing_docs.code_parser import CodeParseError, parse_code


def chunks(source, path="pkg/mod.py"):
    return {c.qualname: c for c in parse_code(path, source)}


def test_function_details():
    f = chunks('def f(a, /, b: int = 1, *args, c="x", **kw) -> str:\n    """Doc."""\n')["f"]
    assert f.id == "pkg/mod.py::f"
    assert [(p.name, p.kind, p.default) for p in f.params] == [
        ("a", "positional", None),
        ("b", "positional", "1"),
        ("args", "var_positional", None),
        ("c", "keyword", "'x'"),
        ("kw", "var_keyword", None),
    ]
    assert f.returns == "str"
    assert f.docstring == "Doc."


def test_class_methods_and_fields():
    result = chunks(
        "class A(B):\n    x: int = 1\n    def go(self, n): ...\n    def _hid(self): ...\n"
    )
    assert result["A"].fields == {"x": "int = 1"}
    assert result["A.go"].kind == "method"
    assert [p.name for p in result["A.go"].params] == ["n"]
    assert result["A.go"].is_public and not result["A._hid"].is_public


def test_endpoints_commands_flags_and_env():
    result = chunks(
        "import os, click\n"
        "@app.get('/users/{id}')\ndef read(id): ...\n"
        "@app.route('/x', methods=['POST'])\ndef x(): ...\n"
        "@cli.command()\n@click.option('--dry-run/--no-dry-run')\ndef sync_all(dry_run): ...\n"
        "LIMIT = int(os.getenv('APP_LIMIT', '5'))\n"
        "p.add_argument('--verbose')\n"
    )
    assert (result["read"].kind, result["read"].aliases) == (
        "endpoint",
        ["/users/{id}", "GET /users/{id}"],
    )
    assert "POST /x" in result["x"].aliases
    assert result["sync_all"].kind == "cli_command"
    assert result["sync_all"].aliases == ["sync-all", "--dry-run", "--no-dry-run"]
    assert result["LIMIT"].aliases == ["APP_LIMIT"]
    assert result["<module>"].aliases == ["--verbose"]


def test_dict_get_is_not_an_endpoint():
    assert chunks("@cache.get('key')\ndef f(): ...\n")["f"].kind == "function"


def test_settings_env_prefix():
    result = chunks(
        "class S(BaseSettings):\n"
        "    model_config = SettingsConfigDict(env_prefix='app_')\n"
        "    timeout: int = 3\n"
    )
    assert result["S"].kind == "config"
    assert result["S"].aliases == ["APP_TIMEOUT"]


def test_guarded_overloaded_and_property_definitions():
    result = parse_code(
        "m.py",
        "if A:\n    def f(): return 1\nelse:\n    def f(): return 2\n"
        "@overload\ndef g(x: int): ...\ndef g(x): ...\n"
        "class C:\n    @property\n    def p(self): ...\n    @p.setter\n    def p(self, v): ...\n",
    )
    assert [c.id for c in result] == [
        "m.py::f", "m.py::f#2", "m.py::g", "m.py::C", "m.py::C.p", "m.py::C.p.setter",
    ]  # fmt: skip


def test_syntax_error_and_edge_files():
    with pytest.raises(CodeParseError):
        parse_code("m.py", "def (:")
    assert parse_code("m.py", "") == []
    assert len(parse_code("m.py", "\ufeffdef f():\r\n    pass\r\n")) == 1
