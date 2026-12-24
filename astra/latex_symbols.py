"""Parse non-HTML equation identifiers and structural evidence from TeX."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import re
import unicodedata

from .symbols import char_latex
from .validate import ACCENT, EXPONENT, FONTS, GREEK, OLD_FONTS, TEXTLIKE, argument, group

ATOM = re.compile(r"\\[A-Za-z@]+|\\.|[A-Za-z]{3,}|[A-Za-z]|\d+|[^\s]")
WRAPPERS = {**FONTS, **{k: v for k, v in OLD_FONTS.items() if v}, "mathrm": "mathrm"}
ACCENTS = {**ACCENT, "underline": "underline"}
WORDS = set("arg argmax argmin min max sup inf softmax sigmoid relu tanh diag tr rank var cov sign sgn mod det exp log ln sin cos tan lim if else otherwise for and or with where in".split())
ROLES = {"sum": "sum_index", "prod": "product_index", "coprod": "product_index",
         "int": "integration_variable", "iint": "integration_variable", "iiint": "integration_variable",
         "oint": "integration_variable", "lim": "limit_variable", "liminf": "limit_variable", "limsup": "limit_variable",
         **dict.fromkeys(("max", "min", "sup", "inf", "argmax", "argmin"), "optimization_variable")}
WORD_PATTERN = re.compile(r"(?<![A-Za-z\\])(?:" + "|".join(sorted(WORDS, key=lambda x: (-len(x), x)))
                          + r")(?![A-Za-z])")
LIMIT_SEP = {"=", r"\in", r"\to", r"\rightarrow", r"\le", r"\leq", "<"}
DECLARATION = re.compile(r"^\\in(?![A-Za-z])\s*(\\mathbb\s*\{[A-Z]\}(?:\^\{?[^{}\s,]+\}?)?|\\\{[^}]*\\\}|\[[^\]]+\])")


@dataclass(frozen=True)
class Identifier:
    """One parsed symbol occurrence and any source-verifiable metadata."""

    base: str
    style: str | None = None
    accents: tuple[str, ...] = ()
    sub: str | None = None
    sup: str | None = None
    roles: tuple[str, ...] = ()
    declared_type: str | None = None

    def key(self, discard_superscripts=False):
        """Return the default or superscript-discarding identifier key."""
        base = f"\\{self.style}{{{self.base}}}" if self.style else self.base
        for accent in reversed(self.accents):
            base = f"\\{accent}{{{base}}}"
        sub = self.sub
        if sub is not None and discard_superscripts:
            sub = re.sub(r"\\(?:rm|mathrm|text|textrm|mathit|mathbf)(?![A-Za-z])|[{}\s]", "", sub)
        if sub:
            base += "_{" + sub + "}"
        if self.sup and not discard_superscripts and keeps_sup(self.sup, sub):
            if re.fullmatch(r"'+|(?:\\prime)+", self.sup):
                base += "'" * (self.sup.count("prime") or self.sup.count("'"))
            else:
                base += "^{" + self.sup + "}"
        return base


def keeps_sup(sup, sub):
    """Apply the current MathML identity rules to a TeX superscript."""
    return not EXPONENT.fullmatch(sup) and (
        sup in ("*", "+", r"\ast", r"\star") or sup.startswith("(")
        or bool(re.fullmatch(r"'+|(?:\\prime)+", sup))
        or bool(sub and re.fullmatch(r"[A-Za-z]", sup)))


def base_at(tokens, i):
    """Unwrap style, accents and braced identifiers while keeping embedded scripts."""
    if i >= len(tokens):
        return None, i
    token = tokens[i]
    command = token[1:].rstrip("*") if token.startswith("\\") else ""
    if command in WRAPPERS or command in ACCENTS or token == "{":
        inside, stop = argument(tokens, i + 1 if command else i)
        base, tail = atom_at(inside, 0)
        if base is None or tail != len(inside):
            return None, i + 1
        if command in WRAPPERS:
            base = replace(base, style=WRAPPERS[command] or base.style)
        if command in ACCENTS:
            base = replace(base, accents=(ACCENTS[command], *base.accents))
        return base, stop
    if command in GREEK or re.fullmatch(r"[A-Za-z]", token):
        return Identifier(token), i + 1
    if len(token) == 1 and not token.isascii():
        val = char_latex(token)
        if val[1:] in GREEK or ("GREEK" in unicodedata.name(token, "") and val.isalpha()):
            return Identifier(val), i + 1
    return None, i + 1


def script_text(tokens):
    """Join script tokens without conflating adjacent control words and letters."""
    return "".join(token + (" " if re.fullmatch(r"\\[A-Za-z@]+", token)
                   and i + 1 < len(tokens) and tokens[i + 1][0].isalpha() else "")
                   for i, token in enumerate(tokens))


def script_argument(tokens, start):
    """Consume one script atom, including an argument to a style wrapper."""
    value, end = argument(tokens, start)
    if value and end == start + 1 and value[0].removeprefix("\\") in (WRAPPERS.keys() | ACCENTS.keys()):
        if end < len(tokens) and tokens[end] == "{":
            inner, end = group(tokens, end)
            value = [*value, "{", *inner, "}"]
    return value, end


def atom_at(tokens, i):
    """Read one identifier and trailing TeX subscript or superscript tokens."""
    base, end = base_at(tokens, i)
    if base is None:
        return None, end
    sub, sup, primes = base.sub, base.sup, ""
    while end < len(tokens) and tokens[end] in ("_", "^", "'"):
        sep = tokens[end]
        if sep == "'":
            primes += "'"
            end += 1
        else:
            expr, end = script_argument(tokens, end + 1)
            if sep == "_":
                sub = script_text(expr)
            else:
                sup = script_text(expr)
    return replace(base, sub=sub, sup=(sup or "") + primes or None), end


def scan(tokens, role=None):
    """Yield symbols, tracking operator bounds and independent exponent symbols."""
    i = 0
    while i < len(tokens):
        token = tokens[i]
        cmd = token[1:].rstrip("*") if token.startswith("\\") else ""
        if token in WORDS and token not in ROLES:
            i += 1
            continue
        if cmd in ROLES or token in ROLES:
            function = cmd or token
            i += 1
            while i < len(tokens) and tokens[i] in (r"\limits", r"\nolimits"):
                i += 1
            while i < len(tokens) and tokens[i] in ("_", "^"):
                subscript = tokens[i] == "_"
                value, i = script_argument(tokens, i + 1)
                if subscript:
                    stop = next((j for j, t in enumerate(value) if t in LIMIT_SEP), len(value))
                    yield from scan(value[:stop], ROLES[function])
                    yield from scan(value[stop + 1:])
                else:
                    yield from scan(value)
            continue
        if cmd in ("begin", "end"):
            env, i = argument(tokens, i + 1)
            if cmd == "begin" and "".join(env) in ("array", "alignedat") and i < len(tokens):
                _, i = argument(tokens, i)
            continue
        if cmd in ("multirow", "multicolumn"):
            i += 1
            for _ in range(3):
                _, i = argument(tokens, i)
            continue
        base, end = atom_at(tokens, i)
        if base:
            i = end
            if base.style == "mathbb" and re.fullmatch(r"[A-Z]", base.base):
                yield from scan(ATOM.findall(base.sub or ""))
                if base.sup and not re.fullmatch(r"[a-z0-9]", base.sup):
                    yield from scan(ATOM.findall(base.sup))
                continue
            if base.base != "e" or not base.sup or base.sub:
                declared = DECLARATION.match("".join(tokens[i:]))
                yield replace(base, declared_type=declared[1] if declared else None,
                              roles=(role,) if role else ())
            if base.sup and not keeps_sup(base.sup, base.sub) and not EXPONENT.fullmatch(base.sup):
                yield from scan(ATOM.findall(base.sup))
            continue
        if cmd in TEXTLIKE:
            start = i + 2 if tokens[i + 1:i + 2] == ["*"] else i + 1
            _, i = argument(tokens, start)
        elif token in ("{", "_", "^"):
            value, i = argument(tokens, i if token == "{" else i + 1)
            yield from scan(value, role)
        else:
            i = end


@lru_cache(maxsize=16384)
def parsed_symbols(latex):
    """Parse already expanded TeX once for both identity variants."""
    tex = re.sub(r"(?<!\\)%[^\n]*", "", latex)
    tex = re.sub(r"\\\\\*?\[[^\]]*\]|\\(?:left|right|big|Big|bigg|Bigg)[lrm]?\s*(?:\.|(?=\\|[^A-Za-z]))", " ", tex)
    tex = WORD_PATTERN.sub(lambda m: "\\" + m[0] if m[0] in ROLES else " ", tex)
    return tuple(scan(ATOM.findall(tex)))


def collect(latex, discard_superscripts=False):
    """Aggregate identifiers with frequency, up to four superscripts and evidence."""
    records = {}
    for symbol in parsed_symbols(latex):
        key = symbol.key(discard_superscripts)
        record = records.setdefault(key, {"key": key, "base": symbol.base, "style": symbol.style,
                                         "accents": list(symbol.accents), "sub": symbol.sub, "sups": [],
                                         "roles": [], "count": 0, "declared_types": []})
        record["count"] += 1
        if symbol.sup and symbol.sup not in record["sups"] and len(record["sups"]) < 4:
            record["sups"].append(symbol.sup)
        record["roles"] = sorted(set(record["roles"]) | set(symbol.roles))
        if symbol.declared_type and symbol.declared_type not in record["declared_types"]:
            record["declared_types"].append(symbol.declared_type)
            record["declared_type"] = record["declared_types"][0]
    return records
