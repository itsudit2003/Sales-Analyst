import re
from collections import Counter

import httpx
import pytest

from src.rag import PolicyIndex, api_embedder, chunk_text, load_chunks


def fake_embedder(texts):
    """Word-count vectors: no model download, good enough to test the pipeline."""
    out = []
    for text in texts:
        vec = [0.0] * 256
        for word, n in Counter(re.findall(r"[a-z]+", text.lower())).items():
            vec[hash(word) % 256] += n
        norm = sum(v * v for v in vec) ** 0.5 or 1
        out.append([v / norm for v in vec])
    return out


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    idx = PolicyIndex(fake_embedder, tmp_path_factory.mktemp("chroma"), model_name="fake")
    idx.ingest()
    return idx


def test_chunks_respect_size_and_overlap():
    text = "One is here. Two is here. Three is here. Four is here."
    chunks = chunk_text(text, max_chars=30, overlap_sentences=1)
    assert all(len(c) <= 45 for c in chunks)
    assert chunks[0].split(". ")[-1] in chunks[1]  # the overlap


def test_every_pdf_is_loaded():
    sources = {c.source for c in load_chunks()}
    assert sources == {"kpi_definitions.pdf", "discount_policy.pdf",
                       "returns_policy.pdf", "regional_targets.pdf"}


def test_search_finds_the_right_document(index):
    top = index.search("who approves a discount above 15 percent", k=2)[0]
    assert top.source == "discount_policy.pdf" and top.page == 1


def test_reingest_does_not_duplicate(index):
    first = index.ingest()
    assert index.ingest() == first
    assert index._db.get_collection("policies").count() == first


def test_changing_the_model_requires_reingest(index):
    other = PolicyIndex(fake_embedder, index._db.get_settings().persist_directory, model_name="company-model")
    with pytest.raises(RuntimeError, match="run ingest again"):
        other.search("anything")


def test_api_embedder_batches_and_returns_vectors():
    sizes = []

    def handler(request):
        import json
        inputs = json.loads(request.content)["input"]
        sizes.append(len(inputs))
        data = [{"object": "embedding", "index": i, "embedding": [0.1, 0.2]} for i in range(len(inputs))]
        return httpx.Response(200, json={"object": "list", "data": data, "model": "m",
                                         "usage": {"prompt_tokens": 1, "total_tokens": 1}})

    embed = api_embedder("http://fake/v1", "k", "m", httpx.Client(transport=httpx.MockTransport(handler)))
    assert len(embed(["x"] * 100)) == 100 and sizes == [64, 36]