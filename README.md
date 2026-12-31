# SelfHealing-docs

Finds the documentation that a code change has made inaccurate.

**Status: phase 1 of 5.** The tool lists the doc sections a change may affect. Checking them
with an LLM, repairing them and running as a GitHub Action come next.

## How it works

1. Python files are parsed into functions, classes, endpoints, CLI commands and settings.
2. Markdown files are split into sections, and the code names in each are collected.
3. Sections are linked to code by name and, optionally, by meaning with a local model.
4. Two versions of the code are compared by meaning. Comments, formatting, docstrings and
   local variable names never count as changes.
5. Sections linked to changed code are listed, most certain first.

## Use

```bash
pip install -e ".[embeddings,dev]"

# Doc sections affected by the current branch, including uncommitted work
selfhealing-docs check --base main

# Compare two refs, link by meaning too, and write a JSON report
selfhealing-docs check --base v1.0 --head v1.1 --embeddings --json report.json

# Write the code-to-docs graph to .selfhealing/graph.json
selfhealing-docs index
```

`--embeddings` downloads a small model on first use. It then runs on the CPU without a key.
`check` embeds only the docs and the changed code, and caches the results.

On Windows, keep the virtual environment on a short path: the embedding libraries fail to load
from very long ones. If the `selfhealing-docs` launcher is blocked, `python -m selfhealing_docs`
is the same program.

## Settings

Optional, in `.selfhealing-docs.toml` at the repo root:

```toml
code = ["src/**/*.py"]
docs = ["docs/**/*.md", "README.md"]
exclude = ["**/tests/**", "docs/archive/**"]
similarity_threshold = 0.75
```

Setting `exclude` replaces the default list, which skips tests, changelogs, licences and
issue templates.

## Known limits

- Only Python code and Markdown docs are read.
- A section that neither names the code nor resembles it is not found.
- A change inside a helper is not traced to the public functions that call it.
- Sections are suspects, not confirmed errors. Confirming them is phase 2.
