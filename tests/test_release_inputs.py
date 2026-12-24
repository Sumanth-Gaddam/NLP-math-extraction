"""Release checks for registered paper sources and verified downloads."""

from hashlib import sha256
import os
from pathlib import Path

import pytest

from astra._io import digest
from astra.papers import ROOT, load_manifest
from astra.pipeline_v28 import extract_paper
from scripts.fetch_papers import save_verified


def test_download_hash_mismatch_never_installs_a_source(tmp_path):
    payload = b"<html>fixture</html>"
    output = tmp_path / "html" / "fixture.html"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        save_verified(output, b"<html>changed</html>", sha256(payload).hexdigest(), "html")
    assert not output.exists()
    save_verified(output, payload, sha256(payload).hexdigest(), "html")
    assert output.read_bytes() == payload


def test_registered_paper_extraction():
    """Exercise the real DOM and notation parsers when the paper is available locally."""
    from functools import lru_cache

    import spacy

    paper = load_manifest()["2205.13163"]
    data = Path(os.environ.get("ASTRA_PAPER_DATA", ROOT / "data"))
    path = paper.path(data, "html")
    if not path.is_file():
        pytest.skip("Registered paper HTML is excluded from Git. Fetch 2205.13163 or set ASTRA_PAPER_DATA.")
    assert digest(path) == paper.hashes["html"]
    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    equations, _, _, evidence, _ = extract_paper(data, paper, nlp, lru_cache(maxsize=128)(nlp))
    assert len(equations) == 25
    assert evidence.keys() == equations.keys()
    assert all(row["sha256"] == paper.hashes["html"] for row in evidence.values())
