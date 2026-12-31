from selfhealing_docs.docs_parser import parse_docs


def refs(text):
    return {(r.text, r.context) for s in parse_docs("d.md", text) for r in s.references}


def test_sections_paths_and_lines():
    text = "---\ntitle: x\n---\nIntro\n\n# Config\n\n## Env `VARS`\n\nText\n\nOther\n=====\n\n# Config\n"
    sections = parse_docs("d.md", text)
    assert [(s.id, s.title, s.start_line) for s in sections] == [
        ("d.md", "(intro)", 1),
        ("d.md#config", "Config", 6),
        ("d.md#env-vars", "Config > Env VARS", 8),
        ("d.md#other", "Other", 12),
        ("d.md#config-1", "Config", 15),
    ]
    assert sections[2].content == "## Env `VARS`\n\nText"


def test_front_matter_only_is_not_a_section():
    assert [s.id for s in parse_docs("d.md", "---\na: 1\n---\n# T\n")] == ["d.md#t"]


def test_headings_inside_fences_are_ignored():
    assert len(parse_docs("d.md", "# A\n\n```bash\n# not a heading\n```\n")) == 1


def test_inline_references():
    found = refs(
        "Call `Client.get(url, timeout=3)`, `retries`, `--dry-run`, `GET /a/{b}`, `sync-all`."
    )
    assert {
        ("Client.get", "inline"), ("timeout", "inline"), ("retries", "inline"),
        ("--dry-run", "inline"), ("GET /a/{b}", "inline"), ("sync-all", "inline"),
    } <= found  # fmt: skip


def test_prose_only_yields_code_like_names():
    found = {
        t
        for t, _ in refs("Use load_data or run() with HttpClient and/or APP_KEY to get the value.")
    }
    assert found == {"load_data", "run", "HttpClient", "APP_KEY"}


def test_python_fence_marks_module_references():
    found = {
        t
        for t, _ in refs(
            "```python\nimport requests\nfrom pkg import Client\nrequests.get('u')\nClient(retries=2)\n```"
        )
    }
    assert {"module:requests.get", "pkg.Client", "Client", "retries"} <= found
    assert "requests.get" not in found


def test_names_defined_by_an_example_are_not_references():
    found = {t for t, _ in refs("```python\nasync def main():\n    go()\nrun(main())\n```")}
    assert found == {"go", "run"}
