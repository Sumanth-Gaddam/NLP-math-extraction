"""Portable, source-independent equation and text evidence."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import cached_property, lru_cache

from bs4 import BeautifulSoup, Tag


@lru_cache(maxsize=2048)
def math_node(fragment: str) -> Tag:
    """Parse one presentation MathML fragment.

    Returns
    -------
    Tag
        Math root shared by read-only consumers.
    """
    return BeautifulSoup(fragment, "lxml").math


@dataclass
class InlineMath:
    """Inline LaTeX and optional presentation markup for one placeholder."""

    latex: str
    mathml: str = ""


@dataclass
class TextParagraph:
    """Ordered sentences with paragraph-local numbered inline placeholders."""

    id: str | None
    text: str
    sentences: list[str]
    inline: list[InlineMath]
    links: list[str] = field(default_factory=list)
    in_float: bool = False
    use_for_meanings: bool = True

    @cached_property
    def maths(self) -> list[Tag]:
        """Resolve the presentation trees in placeholder order.

        Returns
        -------
        list of Tag
            Math trees in the paragraph.
        """
        return [math_node(item.mathml) for item in self.inline]

    def render(self, text: str, limit: int = 120) -> str:
        """Restore inline TeX in a paragraph excerpt.

        Returns
        -------
        str
            The source sentence with dollar-delimited math.
        """
        def replace(match):
            """Return the requested inline annotation with its evidence-length limit."""
            latex = self.inline[int(match[1])].latex
            return "$" + (latex if len(latex) <= limit else latex[:limit] + "…") + "$"
        return re.sub(r"\s+([,.;:)])", r"\1", re.sub(r"⟦(\d+)⟧", replace, text)).strip()


@dataclass
class TextCorpus:
    """Paragraphs and their sentences for one source paper."""

    paper_id: str
    paragraphs: list[TextParagraph]
    # Some HTML paragraph IDs are absent. Preserve the document's first-ID
    # lookup for reference links and the preceding-paragraph refinement.
    reference_links: dict[str, list[str]] = field(default_factory=dict)
    previous_paragraph: dict[str, int] = field(default_factory=dict)


@dataclass
class EquationRecord:
    """Selected display with source coordinates and presentation evidence."""

    paper_id: str
    eq_id: str
    latex: str
    source_track: str
    location: dict
    labels: list[str]
    context_paragraphs: list[int | None]
    mathml: list[str] = field(default_factory=list)
    relation_mathml: list[str] = field(default_factory=list)
    anchors: list[str] = field(default_factory=list)
    relation_anchors: list[str] = field(default_factory=list)
    audit_trail: dict = field(default_factory=dict)
    reconstruction_confidence: str | None = None

    def display(self) -> dict:
        """Project the common fields into the published HTML-compatible record.

        Returns
        -------
        dict
            Display for the shared dataset assembly.
        """
        return {"paper_id": self.paper_id, "equation": self.latex,
                "equation_labels": self.labels, "source": self.location,
                "audit-trail": self.audit_trail}


@dataclass
class Paper:
    """All selected equation and text evidence from one track."""

    equations: list[EquationRecord]
    corpus: TextCorpus
    status: str = "ok"
    failures: list[dict] = field(default_factory=list)
    uncapped_equations: list[EquationRecord] = field(default_factory=list)
