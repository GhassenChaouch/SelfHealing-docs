import numpy as np

from selfhealing_docs.code_parser import parse_code
from selfhealing_docs.docs_parser import parse_docs
from selfhealing_docs.embeddings import LocalEmbedder
from selfhealing_docs.graph import build_graph

CODE = """
class Client:
    def __init__(self, timeout=5): ...
    def connect(self): ...
class Pool:
    def connect(self): ...
def get(url): ...
"""


def links(doc, code=CODE, path="src/pkg/_client.py", **kwargs):
    graph = build_graph(parse_code(path, code), parse_docs("d.md", doc), **kwargs)
    return {link.chunk_id.split("::")[1]: link.score for link in graph.links}


def test_class_mention_also_links_constructor():
    assert links("Create a `Client`.") == {"Client": 0.9, "Client.__init__": 0.9}


def test_reexported_name():
    assert links("Use `pkg.Client.connect`.") == {"Client.connect": 1.0}


def test_heading_resolves_ambiguous_method():
    assert links("# Pool\n\nCall `connect()`.")["Pool.connect"] == 0.9
    assert "Client.connect" not in links("# Pool\n\nCall `connect()`.")
    assert links("Call `connect()`.") == {"Client.connect": 0.45, "Pool.connect": 0.45}


def test_third_party_call_is_not_linked():
    assert links("```python\nimport requests\nrequests.get('u')\n```") == {}
    assert links("```python\nimport pkg\npkg.get('u')\n```") == {"get": 0.9}


def test_parameter_mention():
    assert links("The `timeout` is 5 seconds.") == {"Client.__init__": 0.5}


def test_very_common_names_are_ignored():
    code = "".join(f"class C{i}:\n    def run(self): ...\n" for i in range(8))
    assert links("Call `run()`.", code) == {}


class FakeEmbedder:
    def embed(self, texts):
        return np.array([[1.0, 0.0] if "network" in t else [0.0, 1.0] for t in texts])


def test_embedding_links_fill_gaps():
    code = 'def fetch():\n    """network"""\ndef other(): ...\n'
    doc = "# Slow network\n\nIt waits."
    assert links(doc, code) == {}
    assert links(doc, code, embedder=FakeEmbedder()) == {"fetch": 1.0}
    assert links(doc, code, embedder=FakeEmbedder(), embed_only={"other"}) == {}


def test_embedding_cache_is_reused_and_survives_damage(tmp_path):
    class Encoder:
        calls = 0

        def embed(self, texts, batch_size):
            Encoder.calls += len(texts)
            return [np.ones(3) for _ in texts]

    path = tmp_path / "c" / "e.npz"
    first = LocalEmbedder(cache_path=path)
    first._encoder = Encoder()
    assert first.embed(["a", "b", "a"]).shape == (3, 3)
    second = LocalEmbedder(cache_path=path)
    second._encoder = Encoder()
    second.embed(["a", "b"])
    assert Encoder.calls == 2
    path.write_bytes(b"broken")
    third = LocalEmbedder(cache_path=path)
    third._encoder = Encoder()
    assert third.embed(["a"]).shape == (1, 3)
