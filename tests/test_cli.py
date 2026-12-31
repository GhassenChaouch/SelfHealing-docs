"""End to end, against real git repositories."""

import json
import subprocess

import pytest

from selfhealing_docs.cli import main
from selfhealing_docs.snapshot import Config

CODE = "class Client:\n    def __init__(self, timeout=5):\n        self.timeout = timeout\n\ndef ping(host):\n    return host\n"
DOCS = "# Client\n\n`Client` waits `timeout` seconds (default 5).\n\n# Ping\n\nCall `ping(host)`.\n\n# License\n\nMIT\n"


@pytest.fixture
def repo(tmp_path):
    def git(*args):
        identity = [
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.test",
            "-c",
            "commit.gpgsign=false",
        ]
        subprocess.run(["git", *identity, *args], cwd=tmp_path, check=True, capture_output=True)

    def commit(files):
        for name, text in files.items():
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if text is None:
                path.unlink()
            else:
                path.write_text(text, encoding="utf-8")
        git("add", "-A")
        git("commit", "-qm", "x")

    git("init", "-q", "-b", "main")
    commit({"src/pkg/client.py": CODE, "docs/guide é.md": DOCS})
    return tmp_path, git, commit


def run(root, *args):
    out = root / "out" / "report.json"
    code = main(["check", "--root", str(root), "--base", "main", "--json", str(out), *args])
    assert code == 0
    return json.loads(out.read_text(encoding="utf-8"))


def titles(report):
    return [s["section"]["heading_path"][-1] for s in report["suspects"]]


def test_only_the_affected_section_is_suspected(repo):
    root, git, commit = repo
    git("checkout", "-qb", "feature")
    commit({"src/pkg/client.py": CODE.replace("timeout=5", "timeout=9")})
    report = run(root, "--head", "feature")
    assert titles(report) == ["Client"]
    assert report["changes"][0]["details"][0]["old"] == "5"
    assert "timeout=9" in report["changes"][0]["new_source"]


def test_working_tree_and_deleted_file(repo):
    root, _, _ = repo
    (root / "src/pkg/client.py").unlink()
    report = run(root)
    assert titles(report) == ["Client", "Ping"]
    assert {c["kind"] for c in report["changes"]} == {"removed"}


def test_changes_made_on_main_later_are_not_blamed_on_the_branch(repo):
    root, git, commit = repo
    git("checkout", "-qb", "feature")
    commit({"notes.txt": "hi"})
    git("checkout", "-q", "main")
    commit({"src/pkg/client.py": CODE.replace("timeout=5", "timeout=9")})
    assert run(root, "--head", "feature")["changes"] == []


def test_syntax_error_is_reported_not_treated_as_removal(repo, capsys):
    root, _, _ = repo
    (root / "src/pkg/client.py").write_text("def (", encoding="utf-8")
    report = run(root)
    assert report["changes"] == [] and len(report["warnings"]) == 1
    assert "could not parse" in capsys.readouterr().err


def test_new_public_code_without_docs(repo):
    root, _, _ = repo
    (root / "src/pkg/new.py").write_text("def shiny(): ...\ndef _hidden(): ...\n", encoding="utf-8")
    assert run(root)["undocumented"] == ["src/pkg/new.py::shiny"]


def test_index_writes_graph_outside_git_too(tmp_path):
    (tmp_path / "a.py").write_text("def f(): ...\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("Use `f()`.\n", encoding="utf-8")
    assert main(["index", "--root", str(tmp_path)]) == 0
    graph = json.loads((tmp_path / ".selfhealing/graph.json").read_text(encoding="utf-8"))
    assert [link["chunk_id"] for link in graph["links"]] == ["a.py::f"]


def test_bad_ref_and_bad_config_fail_cleanly(repo, capsys):
    root, _, _ = repo
    assert main(["check", "--root", str(root), "--base", "nope"]) == 2
    (root / ".selfhealing-docs.toml").write_text("cod = []\n", encoding="utf-8")
    assert main(["check", "--root", str(root), "--base", "main"]) == 2
    assert "unknown setting(s): cod" in capsys.readouterr().err


def test_default_file_selection():
    config = Config()
    assert config.is_code("a.py") and config.is_code("src/x/a.py")
    assert not config.is_code("tests/a.py") and not config.is_code("x/test_a.py")
    assert not config.is_code(".venv/lib/a.py")
    assert config.is_docs("docs/a.md") and not config.is_docs("CHANGELOG.md")


def test_sections_naming_the_changed_detail_rank_first(repo, capsys):
    root, _, commit = repo
    commit(
        {"docs/guide é.md": "# Basics\n\nCreate a `Client`.\n\n# Waiting\n\n`Client(timeout=5)`\n"}
    )
    (root / "src/pkg/client.py").write_text(
        CODE.replace("timeout=5", "timeout=9"), encoding="utf-8"
    )
    report = run(root)
    assert [(s["section"]["heading_path"][0], s["likely"]) for s in report["suspects"]] == [
        ("Waiting", True),
        ("Basics", False),
    ]
    assert "Basics" not in capsys.readouterr().out


def test_parameter_shared_by_many_functions(repo):
    root, _, commit = repo
    code = "".join(f"def call_{i}(proxies=None):\n    return {i}\n" for i in range(8))
    commit({"src/pkg/api.py": code, "docs/p.md": "# Routing\n\n```python\nproxies = {}\n```\n"})
    # One of eight changed: too weak. All changed: likely.
    (root / "src/pkg/api.py").write_text(
        code.replace("proxies=None", "proxy=None", 1), encoding="utf-8"
    )
    assert titles(run(root)) == []
    (root / "src/pkg/api.py").write_text(
        code.replace("proxies=None", "proxy=None"), encoding="utf-8"
    )
    report = run(root)
    assert titles(report) == ["Routing"] and report["suspects"][0]["likely"]
