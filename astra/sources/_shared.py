"""Presentation and selection utilities shared by TeX and PDF readers."""
import re
from functools import lru_cache
from html import escape

from latex2mathml import exceptions
from latex2mathml.converter import convert

from ..meanings import split_sentences
from ..schema import InlineMath, TextParagraph

CAP = 25
CONVERSION_ERRORS = tuple(value for name, value in vars(exceptions).items()
                          if name.endswith("Error"))
RELATION = r"(?:=|<|>|:=|\\(?:leq?|geq?|neq?|approx|equiv|sim|simeq|cong|propto|ll|gg|triangleq|coloneqq|preceq|succeq|Rightarrow|implies|iff|to|rightarrow|longrightarrow|mapsto|subseteq?|supseteq?|in)(?![A-Za-z]))"
DIAGRAM = re.compile(r"\\(?:pgfpicture|lxSVG@\w+|xy\b)|\\begin\{(?:tikzpicture|CD)\}")


@lru_cache(maxsize=4096)
def presentation(latex):
    """Convert standard math commands into local presentation MathML.

    Returns
    -------
    str
        MathML with the input as alttext. An empty presentation signals failure.
    """
    parsed = re.sub(r"\\(?:bm|boldsymbol)(?![A-Za-z])", r"\\mathbf", latex)
    if r"\\" in parsed and not parsed.lstrip().startswith(r"\begin{"):
        parsed = r"\begin{aligned}" + parsed + r"\end{aligned}"
    try:
        # Attach alttext to the root without changing the presentation.
        return convert(parsed).replace("<math ", f'<math alttext="{escape(latex, quote=True)}" ', 1)
    except (ValueError, KeyError, TypeError, IndexError, StopIteration, RecursionError, *CONVERSION_ERRORS):
        return f'<math alttext="{escape(latex, quote=True)}"></math>'


def paragraph(key, text, inline=(), links=()):
    """Make a sentence-indexed paragraph from reader-provided evidence."""
    clean = re.sub(r"\s+", " ", text).strip()
    return TextParagraph(key, clean, split_sentences(clean),
                         [InlineMath(tex, presentation(tex)) for tex in inline], list(links))


def exclusion(latex):
    """Return the shared document-order eligibility rejection, if any."""
    if DIAGRAM.search(latex):
        return "diagram"
    trimmed = re.sub(r"(?:[\s&,.;]|\\[,;:!> ]|\\q?quad)+$", "", latex)
    if not trimmed:
        return "empty_display"
    if re.search(r"^\s*&?\s*" + RELATION, trimmed):
        return "starts_with_relation_missing_lhs"
    if re.search(r"(?:" + RELATION + r"|[+\-]|\\(?:times|cdot|pm|mp))$", trimmed):
        return "ends_with_operator_or_relation"
    return None
