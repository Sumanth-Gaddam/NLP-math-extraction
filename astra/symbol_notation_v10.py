"""Extract paper-local compound identities while retaining their written notation."""

from dataclasses import dataclass
from functools import lru_cache
import re
import unicodedata

from . import symbols
from .equation_structure_v8 import canonicalize, invalid_controls
from .latex_symbols import keeps_sup
from .schema import math_node
from .sources.pdf import join_atoms

STYLE = {"bold_upright": "mathbf", "bold_math": "boldsymbol", "bold_italic": "boldsymbol",
         "calligraphic": "mathcal", "script": "mathcal", "blackboard": "mathbb",
         "roman": "mathrm", "italic": "mathit", "fraktur": "mathfrak",
         "sans": "mathsf", "monospace": "mathtt"}
INTEGRALS = {"∫", "∬", "∭", "∮", "∯", "∰"}
BOUND = {**dict.fromkeys(INTEGRALS, "integral_limit"), "∑": "sum_index", "∏": "product_index",
         "∐": "product_index", "lim": "limit_index", "argmin": "optimization_index",
         "argmax": "optimization_index", "max": "optimization_index", "min": "optimization_index"}
RELATIONS = {"=", "<", ">", "≤", "≥", "≠", "∈", "→", "≈", "⇒", "⇔", ","}
BAD_PDF = re.compile(r"[\ufffd\ue000-\uf8ff]|\\(?:astraunresolved\b|text\s*\{\?\})")
GREEK = re.compile(r"\\(?:var)?(?:[Aa]lpha|[Bb]eta|[Gg]amma|[Dd]elta|[Ee]psilon|[Zz]eta|[Ee]ta|"
                   r"[Tt]heta|[Ii]ota|[Kk]appa|[Ll]ambda|[Mm]u|[Nn]u|[Xx]i|[Oo]micron|[Pp]i|"
                   r"[Rr]ho|[Ss]igma|[Tt]au|[Uu]psilon|[Pp]hi|[Cc]hi|[Pp]si|[Oo]mega|"
                   r"ell|hbar|imath|jmath|wp)$")
SCRIPT_LABEL = re.compile(r"\\(?:text|mathrm)\{[^{}]+\}$")
LETTERLIKE = {**{c: r"\mathcal{" + unicodedata.normalize("NFKC", c) + "}" for c in "ℬℰℱℋℐℒℳℛℯℊℴ"},
              **{c: r"\mathfrak{" + unicodedata.normalize("NFKC", c) + "}" for c in "ℭℌℑℜℨ"},
              **{c: r"\mathbb{" + unicodedata.normalize("NFKC", c) + "}" for c in "ℂℍℕℙℚℝℤ"}}
PRIMES = str.maketrans({"′": "'", "″": "''", "‴": "'''", "⁗": "''''"})


@dataclass(frozen=True)
class Occurrence:
    """One identifier key with the source-written scripts and structural role."""

    key: str
    written: str
    role: str = "identifier"
    superscript: str = ""


def lexical_atom(value):
    """Recognize variables and named mathematical constants with established TeX forms."""
    if len(value) != 1:
        return None
    if value.isascii():
        return value if value.isalpha() else None
    tex = symbols.char_latex(value)
    return tex if GREEK.fullmatch(tex) or unicodedata.name(value, "").startswith("MATHEMATICAL") else None


def serial(nodes):
    """Serialize a grouped script without flattening nested scripts or control words."""
    out = []
    for node in nodes:
        kind, *args = node
        if kind == "atom":
            value = args[0]
            out.append(symbols.OPS.get(value, symbols.char_latex(value) if len(value) == 1 and not value.isascii() else value))
        elif kind in {"roman_label", "text"}:
            out.append(r"\mathrm{" + args[0] + "}" if kind == "roman_label" else r"\text{" + args[0] + "}")
        elif kind == "style":
            out.append("\\" + STYLE.get(args[0], args[0]) + "{" + serial(args[1]) + "}")
        elif kind == "accent":
            out.append("\\" + args[0] + "{" + serial(args[1]) + "}")
        elif kind == "script":
            out.append(scripted(serial((args[0],)), serial(args[1]), serial(args[2])))
        elif kind == "frac":
            out.append(r"\frac{" + serial(args[0]) + "}{" + serial(args[1]) + "}")
        elif kind == "group":
            out.append("{" + serial(args[0]) + "}")
        else:
            return ""
    return join_atoms(out) if all(out) else ""


def scripted(base, sub, sup):
    """Keep written script grouping and represent primes unambiguously."""
    if sub:
        base += "_{" + sub + "}"
    if sup:
        base += sup if set(sup) == {"'"} else "^{" + sup + "}"
    return base


def significant(sup, sub):
    """Classify an identity-bearing script while retaining every script in evidence."""
    return bool(sup and (keeps_sup(sup, sub) or SCRIPT_LABEL.fullmatch(sup) and
                        not symbols.EXPONENT_RE.fullmatch(sup) and len(sup.split("{", 1)[1][:-1]) >= 2))


def identifier(node):
    """Build a structured identifier rather than interpreting general expressions as names."""
    kind, *parts = node
    if kind == "atom":
        if key := lexical_atom(parts[0]):
            return Occurrence(key, key)
    if kind in {"style", "accent", "group"}:
        children = parts[-1]
        inner = identifier(children[0]) if len(children) == 1 else None
        if not inner and kind == "style" and parts[0] == "roman":
            value = serial(children)
            if re.fullmatch(r"[A-Z]{2,6}", value) and value not in symbols.FUNCTIONS:
                return Occurrence(r"\mathrm{" + value + "}", r"\mathrm{" + value + "}")
        if inner and kind == "group":
            return inner
        if inner and kind == "style" and parts[0] == "blackboard" and r"\mathbb{" + inner.key + "}" in symbols.SET_LATEX:
            return None
        if inner and (kind == "accent" or kind == "style" and parts[0] in STYLE):
            command = parts[0] if kind == "accent" else STYLE[parts[0]]
            prefix = "\\" + command + "{"
            return Occurrence(prefix + inner.key + "}", prefix + inner.written + "}", superscript=inner.superscript)
    if kind == "script":
        base, down, up = parts
        inner = identifier(base)
        sub, sup = serial(down), serial(up)
        if inner and (not down or sub) and (not up or sup):
            return Occurrence(scripted(inner.key, sub, sup if significant(sup, sub) else ""),
                              scripted(inner.written, sub, sup), superscript=sup or inner.superscript)
    return None


def operator(node):
    """Return the raw operator name even when it carries bounds."""
    while node[0] == "script":
        node = node[1]
    return node[1] if node[0] in ("atom", "operator") else ""


def tex_walk(nodes, role="identifier"):
    """Read TeX tree identifiers and distinguish contextual differential operators."""
    pending_integrals = 0
    integration_variable = False
    for i, node in enumerate(nodes):
        kind, *args = node
        op = operator(node)
        if op in INTEGRALS:
            pending_integrals += 1
        elif op in RELATIONS:
            pending_integrals = 0
        if found := identifier(node):
            follower = i + 1 < len(nodes) and identifier(nodes[i + 1])
            is_differential = found.written in {"d", r"\mathrm{d}"} and pending_integrals and follower
            if is_differential:
                pending_integrals -= 1
                integration_variable = True
                continue
            if found.key == "e" and found.superscript:
                if kind == "script":
                    yield from tex_walk(args[2], role)
                continue
            yield Occurrence(found.key, found.written, "integration_variable" if integration_variable else role,
                             found.superscript)
            integration_variable = False
            if kind == "script" and found.superscript and not significant(found.superscript, serial(args[1])):
                if not symbols.EXPONENT_RE.fullmatch(found.superscript) and not SCRIPT_LABEL.fullmatch(found.superscript):
                    yield from tex_walk(args[2], role)
            continue
        if kind == "script":
            base, down, up = args
            if op in BOUND or op == "∂":
                index_role = BOUND.get(op, "differentiation_variable")
                cut = next((j for j, member in enumerate(down) if operator(member) in RELATIONS), len(down))
                yield from tex_walk(down[:cut], index_role)
                yield from tex_walk(down[cut + 1:], role)
            else:
                yield from tex_walk((base,), role)
                yield from tex_walk(down, role)
            if not symbols.EXPONENT_RE.fullmatch(serial(up)):
                yield from tex_walk(up, role)
        elif kind in {"style", "accent", "group"}:
            if kind != "style" or args[0] != "blackboard":
                yield from tex_walk(args[-1], role)
        elif kind == "frac" and derivative(args):
            yield from tex_walk(args[0][1:], role)
            yield from tex_walk(args[1][1:], "differentiation_variable")
        elif kind in {"frac", "root"}:
            for child in args:
                yield from tex_walk(child, role)
        elif kind == "grid":
            for row in args[1]:
                for cell in row:
                    yield from tex_walk(cell, role)


def derivative(children):
    """Recognize derivative fractions through independent numerator and denominator cues."""
    numer, denom = children
    if not numer or len(denom) < 2 or not identifier(denom[1]):
        return False
    cues = {"d", r"\mathrm{d}", r"\partial", "ⅆ"}
    return all(serial((nodes[0],)) in cues for nodes in (numer, denom))


@lru_cache(maxsize=16384)
def from_tex(tex):
    """Use only parsed TeX whose macro operands and tree are understood."""
    if invalid_controls(tex) or BAD_PDF.search(tex):
        return (), ("unresolved_glyphs",)
    parsed = canonicalize(tex)
    if parsed.error or parsed.unknown:
        return (), tuple((parsed.error,) if parsed.error else parsed.unknown)
    return tuple(o for row in parsed.rows for o in tex_walk(row)), ()


def exact_literal(value):
    """Recognize a standalone source mention without dropping a power or operand."""
    parsed = canonicalize(value)
    if parsed.error or parsed.unknown or len(parsed.rows) != 1 or len(parsed.rows[0]) != 1:
        return None
    result = identifier(parsed.rows[0][0])
    return result.key if result and result.written == result.key else None


def native_atom(node):
    """Read native MathML identifiers, recursively preserving scripts and decorations."""
    name = node.name
    parts = symbols.kids(node)
    if name == "mi":
        native = node.get_text(strip=True)
        value = LETTERLIKE.get(native) or symbols.identifier(node)
        if value and value.startswith(r"\bm{"):
            value = value.replace(r"\bm{", r"\boldsymbol{", 1)
        if value and native not in symbols.SET_NAMES and value not in symbols.SET_LATEX:
            return Occurrence(value, value)
        if re.fullmatch(r"[A-Z]{2,6}", native) and node.get("mathvariant") == "normal" and native not in symbols.FUNCTIONS:
            value = r"\mathrm{" + native + "}"
            return Occurrence(value, value)
    if name in {"mrow", "mstyle", "mpadded"}:
        if len(parts) == 1:
            return native_atom(parts[0])
        literal = "".join(part.get_text(strip=True) for part in parts)
        if re.fullmatch(r"[A-Z]{2,6}", literal) and all(part.name == "mi" and
                part.get("mathvariant") == "normal" for part in parts):
            value = r"\mathrm{" + literal + "}"
            return Occurrence(value, value)
    if name in {"mover", "munder"} and len(parts) == 2:
        accent = symbols.accent_of(parts[1])
        if name == "mover" and parts[1].get_text(strip=True) in {"―", "⎯", "‾"}:
            accent = "overline"
        if name == "munder" and parts[1].get_text(strip=True) in {"_", "¯", "‾", "̲"}:
            accent = "underline"
        if accent and (inner := native_atom(parts[0])):
            def wrap(value):
                """Apply the accent around the actual written base."""
                return "\\" + accent + "{" + value + "}"
            return Occurrence(wrap(inner.key), wrap(inner.written), superscript=inner.superscript)
    if name in {"msub", "msup", "msubsup"} and len(parts) == (3 if name == "msubsup" else 2):
        inner = native_atom(parts[0])
        if inner:
            sub = native_script(parts[1]) if name != "msup" else ""
            sup = native_script(parts[-1]) if name != "msub" else ""
            return Occurrence(scripted(inner.key, sub, sup if significant(sup, sub) else ""),
                              scripted(inner.written, sub, sup), superscript=sup or inner.superscript)
    if name == "mmultiscripts" and len(parts) >= 3 and (inner := native_atom(parts[0])):
        # Keep prescripts and all slots in order. An absent slot is real MathML structure.
        tails, prescripts = [], []
        active = tails
        for part in parts[1:]:
            if part.name == "mprescripts":
                active = prescripts
            else:
                active.append("" if part.name == "none" else symbols.serialize(part))
        if all(len(side) % 2 == 0 for side in (tails, prescripts)):
            def pairs(side):
                """Keep each paired index slot even when its neighbor is empty."""
                return "".join("_{" + a + "}^{" + b + "}" for a, b in zip(side[::2], side[1::2]))
            prefix = "{}" + pairs(prescripts) if prescripts else ""
            key = prefix + inner.key + pairs(tails)
            return Occurrence(key, key)
    return None


def native_script(node):
    """Read MathML script spelling with native primes and grouped roman labels."""
    if item := native_atom(node):
        return item.written
    children = symbols.kids(node)
    if node.name in {"mrow", "mstyle"} and children:
        if all(part.name == "mi" and part.get("mathvariant") == "normal" for part in children):
            return r"\mathrm{" + "".join(part.get_text(strip=True) for part in children) + "}"
        return join_atoms(native_script(part) for part in children)
    return symbols.serialize(node).translate(PRIMES)


def native_walk(nodes, role="identifier"):
    """Traverse native presentation elements and record qualified index roles."""
    pending_integrals = 0
    for i, node in enumerate(nodes):
        name = node.name
        children = symbols.kids(node)
        base = children[0] if children and name in {"msub", "msup", "msubsup", "munder", "munderover"} else node
        op = base.get_text(strip=True)
        if op in INTEGRALS:
            pending_integrals += 1
        elif op in RELATIONS:
            pending_integrals = 0
        if found := native_atom(node):
            if found.written in {"d", r"\mathrm{d}"} and pending_integrals and i + 1 < len(nodes) and native_atom(nodes[i + 1]):
                pending_integrals -= 1
                continue
            if found.key != "e" or not found.superscript:
                yield Occurrence(found.key, found.written, role, found.superscript)
            if name in {"msup", "msubsup"} and found.superscript and not significant(
                    found.superscript, symbols.serialize(children[1]) if name == "msubsup" else ""):
                if not symbols.EXPONENT_RE.fullmatch(found.superscript) and not SCRIPT_LABEL.fullmatch(found.superscript):
                    yield from native_walk([children[-1]], role)
        elif name not in {"mo", "mn", "mtext", "mi", "annotation", "annotation-xml", "mspace"}:
            if op in BOUND and base is not node:
                lower_bound = name in {"msub", "msubsup", "munder", "munderover"}
                for j, child in enumerate(children[1:]):
                    terms = symbols.kids(child) if child.name == "mrow" else [child]
                    cut = next((k for k, item in enumerate(terms) if item.get_text(strip=True) in RELATIONS), len(terms))
                    limit = lower_bound and j == 0
                    yield from native_walk(terms[:cut], BOUND[op] if limit else role)
                    if limit:
                        yield from native_walk(terms[cut + 1:], role)
            else:
                yield from native_walk(children, role)


def from_mathml(fragments):
    """Read only presentation roots from the archived native MathML cells."""
    result = []
    for fragment in fragments:
        if fragment and (math := math_node(fragment)) is not None:
            result.extend(native_walk(symbols.presentation_roots(math)))
    return tuple(result)


def distinct(occurrences):
    """Retain identities in first source order while keeping detailed evidence separately."""
    return list(dict.fromkeys(item.key for item in occurrences))
