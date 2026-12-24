"""Regression tests for dependency-based definition ownership."""

import pytest
import spacy

from astra.definitions_v28 import phrase_head, verify_relation, overlap


@pytest.fixture(scope="module")
def nlp():
    """Load the registered dependency parser."""
    return spacy.load("en_core_web_sm", disable=["ner"])


@pytest.mark.parametrize(
    "sentence, description, relation, expected",
    [
        (
            "Let Zsym0 be the state bias function.",
            "state bias function",
            "let",
            True,
        ),
        (
            "The state bias function is denoted by Zsym0.",
            "state bias function",
            "reverse_denoted",
            True,
        ),
        (
            "One obtains the density operators in the regions Zsym0 and Zsym1.",
            "density operators in the regions",
            "prefix",
            False,
        ),
        (
            "The parameter Zsym0 is greater than zero.",
            "greater than zero",
            "direct",
            False,
        ),
        (
            "Zsym0 is not a probability distribution.",
            "probability distribution",
            "direct",
            False,
        ),
        (
            "Zsym0 denotes the learning rate.",
            "learning rate",
            "direct",
            True,
        ),
    ],
)
def test_ownership(nlp, sentence, description, relation, expected):
    """Check explicit grammatical ownership and rejection cases."""
    doc = nlp(sentence)
    start = sentence.index(description)
    end = start + len(description)

    tokens = [t for t in doc if overlap(t, start, end)]
    head = phrase_head(tokens)
    target = next(t for t in doc if t.text == "Zsym0")

    actual = False

    if head is not None:
        actual, _ = verify_relation(
            doc, target, head, tokens, relation
        )

    assert actual == expected
