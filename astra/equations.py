"""Reconstruct selected displays from their archived MathML fragments."""
from __future__ import annotations

import re
from copy import deepcopy
from pathlib import Path

from bs4 import BeautifulSoup, Tag

BIG_OPS = "sum|prod|coprod|int|oint|iint|iiint|bigcup|bigcap|bigoplus|bigotimes|bigvee|bigwedge|bigsqcup"
INTERNAL_OP_RE = re.compile(r"\\(" + BIG_OPS + r")op(\\displaylimits)?(?![A-Za-z])")
LAYOUT_RE = re.compile(r"\\displaystyle(?![A-Za-z])|\\lx@intercol|\\hfil(?:l)?(?![A-Za-z])")
MATH_ID_RE = re.compile(r'<math\b[^>]*?\bid="([^"]+)"')


def clean(tex: str) -> str:
    """Normalize LaTeXML operator and layout macros in a TeX fragment.

    Parameters
    ----------
    tex : str
        Source TeX.

    Returns
    -------
    str
        TeX with standard macros and collapsed whitespace.
    """
    tex = INTERNAL_OP_RE.sub(lambda m: "\\" + m.group(1), tex or "")
    tex = LAYOUT_RE.sub(" ", tex)
    return re.sub(r"\s+", " ", tex).strip()

def fragment_tex(fragment: str) -> tuple[str | None, str | None]:
    """Read the annotation or fallback alttext from a MathML fragment.

    Parameters
    ----------
    fragment : str
        Serialized MathML fragment.

    Returns
    -------
    tuple
        Math element ID and TeX, with None for missing fields.
    """
    soup = BeautifulSoup(fragment, "lxml")
    math = soup.find("math")
    if math is None:
        return None, None
    ann = math.find("annotation", attrs={"encoding": "application/x-tex"})
    tex = ann.get_text() if ann is not None and ann.get_text().strip() else math.get("alttext")
    return math.get("id"), (tex if tex and tex.strip() else None)

def rebuild(fragments: list[str]) -> str | None:
    """Join the original TeX cells of a display in row order.

    Parameters
    ----------
    fragments : list of str
        Serialized MathML fragments in source order.

    Returns
    -------
    str or None
        Rebuilt display, or None if a fragment lacks TeX or the list is empty.
    """
    rows: list[tuple[str, list[str]]] = []
    for fragment in fragments:
        mid, tex = fragment_tex(fragment)
        if tex is None:
            return None
        row = mid.rsplit(".m", 1)[0] if mid and ".m" in mid else f"row{len(rows)}"
        if rows and rows[-1][0] == row:
            rows[-1][1].append(clean(tex))
        else:
            rows.append((row, [clean(tex)]))
    return " \\\\ ".join(" ".join(cells) for _, cells in rows) if rows else None

def loose(tex: str) -> str:
    """Normalize TeX for testing display-string equivalence.

    Parameters
    ----------
    tex : str
        Equation TeX.

    Returns
    -------
    str
        Comparison key without layout commands, braces or spaces.
    """
    tex = clean(tex)
    tex = re.sub(r"\\(?:left|right|big|Big|bigg|Bigg)[lrm]?(?![A-Za-z])", "", tex)
    tex = re.sub(r"\\[,;:!> ]|\\quad|\\qquad|~|&|\\\\", "", tex)
    return re.sub(r"\s+|[{}]", "", tex)


def equation_order(equation_id: str) -> tuple[str, int]:
    """Order equation IDs by paper ID and numeric display counter.

    Parameters
    ----------
    equation_id : str
        Identifier with a paper ID and a hyphen-separated display counter.

    Returns
    -------
    tuple of str and int
        Paper ID and numeric display counter.
    """
    paper, counter = equation_id.rsplit("-", 1)
    return paper, int(counter)


def load_html(html_dir: Path, paper: str) -> BeautifulSoup | None:
    """Read the first versioned HTML file for a paper.

    Parameters
    ----------
    html_dir : Path
        Directory containing the archived HTML files.
    paper : str
        arXiv identifier.

    Returns
    -------
    BeautifulSoup or None
        Parsed LaTeXML document, if an archived file exists.
    """
    files = sorted(html_dir.glob(f"{paper}_*.html"))
    return BeautifulSoup(files[0].read_text(encoding="utf-8", errors="replace"), "lxml") if files else None


def index_html_ids(soup: BeautifulSoup, tag_name: str | None = None) -> dict[str, Tag]:
    """Index the first matching element for each HTML ID.

    Parameters
    ----------
    soup : BeautifulSoup
        Parsed LaTeXML document.
    tag_name : str or None, optional
        Restrict the index to elements of this type.

    Returns
    -------
    dict
        First matching element for each ID in the document.
    """
    index = {}
    for node in soup.find_all(tag_name, id=True):
        index.setdefault(node["id"], node)
    return index


def index_candidates(uncapped: dict) -> dict:
    """Index the uncapped equation inventory by candidate ID.

    Parameters
    ----------
    uncapped : dict
        Uncapped equation records grouped by paper.

    Returns
    -------
    dict
        Candidate records keyed by their uncapped IDs.
    """
    return {c["equation_id"]: c for _, p in sorted(uncapped["papers"].items()) for c in p["candidates"]}


def rebuild_equations(frozen: dict, cands: dict) -> dict:
    """Rebuild the selected equation strings and record their reconstruction status.

    Parameters
    ----------
    frozen : dict
        Selected display records keyed by equation ID.
    cands : dict
        Uncapped candidates keyed by candidate ID.

    Returns
    -------
    dict
        Rebuilt equation records in paper and display order.
    """
    out = {}
    for eid, original in sorted(frozen.items(), key=lambda item: equation_order(item[0])):
        rec = deepcopy(original)
        old = rec["equation"]
        new = rebuild(cands.get(rec["source"]["uncapped_id"], {}).get("original_mathml") or [])
        if new is None:
            status = "NO_ANNOTATION"
        elif new == old:
            status = "IDENTICAL"
        elif loose(new) == loose(old):
            status = "FORMAT_ONLY"
        else:
            status = "CONTENT_CHANGED"
        if new is not None:
            rec["equation"] = new
        rec["audit-trail"]["rebuild_equation_from_tex_annotation"] = (
            "kept previous string (no TeX annotation)" if new is None else
            f"{status.lower()}; source TeX per fragment, rows joined with \\\\")
        out[eid] = rec
    return out
