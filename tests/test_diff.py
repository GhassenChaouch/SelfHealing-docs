import pytest

from selfhealing_docs.code_parser import parse_code
from selfhealing_docs.diff import diff_chunks


def diff(old, new, new_path="m.py"):
    changes = diff_chunks(parse_code("m.py", old), parse_code(new_path, new))
    return [(c.kind, c.chunk.qualname, [str(d) for d in c.details]) for c in changes]


@pytest.mark.parametrize(
    "old, new",
    [
        ("def f(a):\n    return a\n", "def f( a ):  # note\n\n    return (a)\n"),
        ('def f():\n    """Old."""\n    return 1\n', 'def f():\n    """New."""\n    return 1\n'),
        ("def f():\n    x = 1\n    return x\n", "def f():\n    total = 1\n    return total\n"),
        ("def f(): pass\ndef g(): pass\n", "def g(): pass\ndef f(): pass\n"),
    ],
    ids=["format-and-comment", "docstring", "local-rename", "reordered"],
)
def test_harmless_edits_are_not_changes(old, new):
    assert diff(old, new) == []


@pytest.mark.parametrize(
    "old, new",
    [
        ("def f():\n    x = 1\n    return y\n", "def f():\n    y = 1\n    return y\n"),
        (
            "def f():\n    x = 1\n    def g(x): return x\n    return g\n",
            "def f():\n    y = 1\n    def g(x): return y\n    return g\n",
        ),
        (
            "def f():\n    e = 1\n    try: go()\n    except E as e: log(e)\n",
            "def f():\n    x = 1\n    try: go()\n    except E as e: log(x)\n",
        ),
    ],
    ids=["shadows-global", "closure", "except-name"],
)
def test_real_changes_are_not_hidden_by_local_renames(old, new):
    assert diff(old, new) == [("behavior", "f", ["body changed"])]


@pytest.mark.parametrize(
    "old, new, detail",
    [
        ("a, timeout=5", "a, timeout=9", "default changed timeout: 5 -> 9"),
        ("a, timeout=5", "a, timeout_s=5", "param renamed: timeout -> timeout_s"),
        ("a, b=1", "a", "param removed b"),
        ("a", "a, b", "required param added b"),
        ("a", "a, b=1", "param added b: 1"),
        ("a, b=1", "a, b", "default changed b: 1 -> (required)"),
        ("a, b", "b, a", "params reordered: a, b -> b, a"),
        ("a: int", "a: str", "type changed a: int -> str"),
    ],
)
def test_signature_changes(old, new, detail):
    result = diff(f"def f({old}): ...\n", f"def f({new}): ...\n")
    assert result == [("signature", "f", [detail])]


BODY = "(a):\n    result = a + 1\n    return compute(result, 'some long text')\n"


def test_rename_move_add_remove():
    assert diff("def old" + BODY, "def new" + BODY) == [("renamed", "new", ["renamed: old -> new"])]
    assert diff("def f" + BODY, "def f" + BODY, "n.py") == [("moved", "f", ["moved: m.py -> n.py"])]
    assert diff("def f" + BODY, "") == [("removed", "f", ["removed f"])]
    assert diff("", "def f" + BODY) == [("added", "f", ["added f"])]
    assert [c[0] for c in diff("def a(): pass\n", "def b(): pass\n")] == ["removed", "added"]


def test_class_and_constant_changes():
    assert diff(
        "class A:\n    x = 1\n    def f(self): return 1\n",
        "class A:\n    x = 2\n    def f(self): return 1\n",
    ) == [("signature", "A", ["field changed x: = 1 -> = 2"])]
    assert diff("LIMIT = 1\n", "LIMIT = 2\n") == [
        ("signature", "LIMIT", ["value changed LIMIT: LIMIT = 1 -> LIMIT = 2"])
    ]


def test_route_and_env_changes():
    result = diff("@app.get('/a')\ndef f(): ...\n", "@app.get('/b')\ndef f(): ...\n")
    assert "alias removed /a" in result[0][2]
    result = diff("def f(): return os.getenv('A_B')\n", "def f(): return os.getenv('A_C')\n")
    assert result[0][2][:2] == ["alias removed A_B", "alias added A_C"]
