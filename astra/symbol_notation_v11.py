"""Read source-local notation without emitting parts of prose or named operators."""

from collections import Counter
from dataclasses import asdict, replace
from copy import copy
from functools import lru_cache
import re
import unicodedata

import pymupdf

from . import symbol_notation_v10 as v10
from .equation_structure_v7 import OPERATORS
from .equation_structure_v8 import canonicalize, invalid_controls
from .latex_symbols import WORDS
from .schema import math_node
from ._io import digest
from .symbols import presentation_roots

STANDARD = OPERATORS | (WORDS - {"if", "else", "otherwise", "for", "and", "or", "with", "where", "in"})
PROSE = {"if", "else", "otherwise", "for", "and", "or", "with", "where", "subject", "such",
         "then", "therefore", "respectively", "const", "satisfying", "minimize", "maximize"}
LAYOUT = re.compile(r"\\(?:hskip|vskip|kern|mkern)\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)\s*(?:pt|em|mu|ex|cm|mm)\b")
STYLE_TEXT = {"textbf": "mathbf", "textrm": "mathrm", "textit": "mathit", "textsf": "mathsf"}
TEX_TOKEN = re.compile(
    r"[_^]\s*\{[A-Za-z]+\}|\\(?:begin|end|tag|label|operatorname|m(?:athrm|athsf|athtt|box)|"
    r"text[a-z]*)\s*\{[^{}]*\}|\\[A-Za-z@]+|(?<![A-Za-z\\])[A-Za-z]{2,}(?![A-Za-z])")
KEY_WORD = re.compile(r"[A-Za-z]{3,}(?:_[A-Za-z0-9]+)*")
SCRIPT_WORDS = PROSE | STANDARD | {
    "approx", "clean", "clipped", "current", "diag", "eval", "full", "hard", "init", "inner",
    "input", "left", "lower", "main", "new", "noise", "noisy", "norm", "old", "opt", "outer",
    "output", "post", "posterior", "pre", "pred", "prior", "raw", "ref", "right", "soft", "sym",
    "target", "test", "train", "true", "upper", "validation",
}
MATH_FONT = re.compile(r"cm(?:mi|sy|ex|r\d|bx)|ms[ab]|math|stix|rtx|txsys|txexs|pplmi|eufm|rsfs", re.I)


def named_word(word):
    """Recognize lexical naming cues rather than guessing from adjacent one-letter factors."""
    return len(word) >= 3 and (word.isupper() or bool(re.search(r"[a-z][A-Z]", word)))


def normalized_tex(tex):
    """Preserve grouping and exact mathematical text while tagging delimited words."""
    tex = LAYOUT.sub(" ", tex)
    tex = re.sub(r"\\(?:textcolor|color)\s*\{[A-Za-z]+\}", "", tex)
    tex = re.sub(r"\\multicolumn\{\d+\}\{[lcr |]+\}", "", tex)
    tex = re.sub(r"\\(?:hbox|mbox)\s*\{\\multirowsetup\s*\$([^$]*)\$\}", r"\1", tex)
    tex = re.sub(r"\\multirow\{\d+\}\{\*\}\{\$([^$]*)\$\}", r"\1", tex)

    def convert(match):
        """Normalize a matched text-style letter while preserving significant notation."""
        value = match[0]
        if value.startswith("\\"):
            styled = re.fullmatch(r"\\(textbf|textrm|textit|textsf)\s*\{([A-Za-z])\}", value)
            return "\\" + STYLE_TEXT[styled[1]] + "{" + styled[2] + "}" if styled else value
        if not value.isalpha():
            return value
        after = tex[match.end():]
        before = tex[:match.start()]
        if value in STANDARD and (re.match(r"\s*(?:\\left\s*)?[(\[{_^]|\s+", after) or value in {"min", "max", "argmin", "argmax"}):
            return r"\operatorname{" + value + "}"
        if value in PROSE and (len(value) > 2 or re.search(r"[,;&]|\\(?:quad|text|hskip)", before[-9:])):
            return r"\text{" + value + "}"
        if named_word(value) and re.match(r"\s*(?:(?:[_^]\s*(?:\{[^{}]*\}|.))\s*){0,2}(?:\\left\s*)?\(", after):
            return r"\operatorname{" + value + "}"
        return value

    return TEX_TOKEN.sub(convert, tex)


def significant_script(sup, sub):
    """Retain authored lexical qualifiers without splitting their letters."""
    return v10.significant(sup, sub) or sup in SCRIPT_WORDS


def identifier(node):
    """Retain the complete decorated base and source-attached scripts."""
    kind, *parts = node
    if kind == "operator" and (word := parts[0]) not in STANDARD | PROSE and KEY_WORD.fullmatch(word):
        return v10.Occurrence(r"\mathrm{" + word + "}", r"\mathrm{" + word + "}", "named_operator")
    if kind == "style":
        font, children = parts
        if font in {"roman", "sans", "monospace"}:
            word = "".join(n[1] for n in children if n[0] == "atom" and n[1].isascii() and n[1].isalpha())
            if len(word) == len(children) >= 2 and word.casefold() not in STANDARD | PROSE:
                key = "\\" + v10.STYLE[font] + "{" + word + "}"
                return v10.Occurrence(key, key, "named_operator")
    if kind == "script":
        base, down, up = parts
        if (inner := identifier(base)) and (not down or (sub := v10.serial(down))) and (not up or (sup := v10.serial(up))):
            sub = sub if down else ""
            sup = sup if up else ""
            return v10.Occurrence(v10.scripted(inner.key, sub, sup if significant_script(sup, sub) else ""),
                                  v10.scripted(inner.written, sub, sup), inner.role, sup or inner.superscript)
    if kind in {"style", "group", "accent"} and len(parts[-1]) == 1:
        if inner := identifier(parts[-1][0]):
            if kind == "group":
                return inner
            wrapper = parts[0] if kind == "accent" else v10.STYLE.get(parts[0])
            if wrapper:
                if wrapper == "mathbb" and inner.key in {"R", "C", "Q", "Z", "N"}:
                    return None
                return replace(inner, key=f"\\{wrapper}{{{inner.key}}}", written=f"\\{wrapper}{{{inner.written}}}")
    if kind == "atom" and not unicodedata.category(parts[0][0]).startswith("L"):
        return None
    return v10.identifier(node) if kind != "script" else None


def walk(nodes, role="identifier"):
    """Read identifiers and prevent operators, text and label pieces from leaking."""
    pending = 0
    integration_variable = False
    for i, node in enumerate(nodes):
        kind, *parts = node
        op = v10.operator(node)
        if op in v10.INTEGRALS:
            pending += 1
        elif op in v10.RELATIONS - {","}:
            pending = 0
        if (item := identifier(node)) is not None:
            if pending and item.written in {"d", r"\mathrm{d}"} and i + 1 < len(nodes) and identifier(nodes[i + 1]):
                pending -= 1
                integration_variable = True
                continue
            if item.key == "e" and item.superscript and kind == "script":
                yield from walk(parts[2], role)
                continue
            yield replace(item, role="integration_variable" if integration_variable else
                          (item.role if item.role != "identifier" else role))
            integration_variable = False
            if kind == "script" and item.superscript and not significant_script(item.superscript, v10.serial(parts[1])):
                if not v10.symbols.EXPONENT_RE.fullmatch(item.superscript) and not v10.SCRIPT_LABEL.fullmatch(item.superscript):
                    yield from walk(parts[2], "exponent_variable")
        elif kind == "script":
            base, down, up = parts
            if op in v10.BOUND:
                cut = next((j for j, member in enumerate(down) if v10.operator(member) in v10.RELATIONS), len(down))
                yield from walk(down[:cut], v10.BOUND[op])
                yield from walk(down[cut + 1:], role)
                yield from walk(up, role)
            elif base[0] == "operator":
                # Operator subscripts are label/qualifier text unless their role is a bound above.
                continue
            elif base[0] == "style" and base[1] == "blackboard":
                yield from walk(down, role)
                yield from walk(up, "dimension_variable")
            else:
                yield from walk((base,), role)
                # A non-identifier base doesn't make every script glyph a paper variable.
                if v10.operator(base) not in {")", "]", "}", "⟩", "|", "‖", "⌋", "⌉"} and base[0] != "fence" and v10.serial(down) not in SCRIPT_WORDS:
                    yield from walk(down, role)
                script = v10.serial(up)
                if script not in SCRIPT_WORDS and not v10.SCRIPT_LABEL.fullmatch(script) and not v10.symbols.EXPONENT_RE.fullmatch(script):
                    yield from walk(up, role)
        elif kind in {"group", "accent", "style"}:
            if (kind == "style" and parts[0] in {"roman", "sans", "monospace", "blackboard"} and
                all(x[0] == "atom" and x[1].isascii() and x[1].isalpha() for x in parts[-1])):
                continue
            yield from walk(parts[-1], role)
        elif kind in {"root", "binomial", "frac"}:
            left, right = parts
            if kind == "frac" and v10.derivative(parts):
                yield from walk(left[1:], role)
                yield from walk(right[1:], "differentiation_variable")
            else:
                yield from walk(left, role)
                yield from walk(right, role)
        elif kind == "grid":
            for row in parts[1]:
                for cell in row:
                    yield from walk(cell, role)
        elif kind == "substack":
            for row in parts[0]:
                yield from walk(row, role)


@lru_cache(maxsize=16384)
def from_tex(tex):
    """Return notation and diagnostic issues for one source display."""
    if invalid_controls(tex) or v10.BAD_PDF.search(tex):
        return (), ("unresolved_glyphs",)
    result = canonicalize(normalized_tex(tex))
    if result.error or result.unknown:
        return (), (result.error,) if result.error else result.unknown
    return tuple(value for row in result.rows for value in walk(row)), ()


def exact_literal(value):
    """Return one identity only when it consumes the complete formula."""
    parsed = canonicalize(normalized_tex(value))
    if parsed.error or parsed.unknown or len(parsed.rows) != 1 or len(parsed.rows[0]) != 1:
        return None
    item = identifier(parsed.rows[0][0])
    return item.key if item and item.key == item.written else None


def from_native(fragments):
    """Use presentation MathML when TeX fallback would lose multiscripts or markup."""
    result = []
    for frag in fragments:
        if not frag or (math := math_node(frag)) is None:
            continue
        math = copy(math)
        for node in math.select("mphantom, merror"):
            node.decompose()
        result.extend(v10.native_walk(presentation_roots(math)))
    return tuple(o for o in result if o.key not in {"⟨", "⟩", "⌊", "⌋", "⌈", "⌉", "∂", "∇"})


@lru_cache(maxsize=8)
def pdf_document(path, expected):
    """Open the original version after matching the frozen source digest."""
    if digest(path) != expected:
        raise ValueError(f"PDF source digest changed for {path.name}")
    return pymupdf.open(path)


def pdf_words(root, location):
    """Read complete original words from the local crop with their PDF fonts."""
    if not {"file", "sha256", "page", "bbox"} <= location.keys():
        return []
    path = root / "data/pdf" / location["file"]
    doc = pdf_document(path, location["sha256"])
    clip = pymupdf.Rect(location["bbox"]) + (-1, -2, 1, 2)
    raw = doc[location["page"] - 1].get_text("dict", clip=clip, flags=pymupdf.TEXTFLAGS_TEXT)
    return [(span["text"], span["font"]) for block in raw["blocks"] for line in block.get("lines", ())
            for span in line["spans"]]


def pdf_fragment(key, words):
    """Reject singleton letters that the original crop places inside prose words."""
    if not re.fullmatch(r"[A-Za-z]", key):
        return False
    hits = [(word, font) for span, font in words for word in re.findall(r"[A-Za-z]+", span) if key in word]
    return bool(hits) and all(len(word) >= 3 and (not MATH_FONT.search(font) or word.casefold() in STANDARD | PROSE)
                              for word, font in hits)


def read_equation(root, track, record, frozen, inline_keys, resolved_tex=None):
    """Create a corrected per-equation symbol candidate from one source track."""
    tex = resolved_tex or record.latex
    structured, issues = from_tex(tex)
    method = "v11_structured_tex"
    withheld = {}
    if track == "html":
        native = from_native(record.mathml)
        if issues or any("<mmultiscripts" in frag for frag in record.mathml):
            selected = native
            method = "v11_native_mathml"
        else:
            selected = structured
            method = "v11_html_authored_alttext"
    elif track == "pdf":
        method = "v11_pdf_glyph_corroboration"
        originals = pdf_words(root, record.location)
        baseline = {exact_literal(key) or key for key in frozen["baseline"]}
        if issues or "explicit_pdf_glyph_uncertainty" in frozen["issues"]:
            selected = ()
        else:
            selected = tuple(o for o in structured if (o.key in baseline or o.key in inline_keys)
                             and not pdf_fragment(o.key, originals))
            counts = Counter(o.key for o in structured)
            for o in structured:
                if o.key not in withheld and (o.key not in baseline | inline_keys or pdf_fragment(o.key, originals)):
                    withheld[o.key] = {"reason": "prose_or_operator_glyph" if pdf_fragment(o.key, originals)
                                      else "uncorroborated_pdf_identity", "occurrences": counts[o.key]}
    else:
        selected = structured
    return {"baseline": frozen["baseline"], "v10": frozen["selected"], "selected": v10.distinct(selected),
            "method": method, "issues": list(issues), "occurrences": [asdict(o) for o in selected],
            "withheld": withheld}
