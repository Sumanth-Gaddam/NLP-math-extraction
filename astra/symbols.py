"""Extract identifiers from the presentation MathML of selected equations."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict

from bs4 import NavigableString, Tag

from .equations import equation_order
from .schema import EquationRecord, math_node

INVISIBLE = {"\u2061", "\u2062", "\u2063", "\u2064", "\u200b", ""}
FUNCTIONS = {
    "sin", "cos", "tan", "cot", "sec", "csc", "sinh", "cosh", "tanh", "arcsin", "arccos", "arctan",
    "log", "ln", "lg", "exp", "max", "min", "sup", "inf", "lim", "liminf", "limsup", "arg", "argmax",
    "argmin", "det", "tr", "Tr", "diag", "sgn", "sign", "var", "Var", "cov", "Cov", "Pr", "dim", "rank",
    "ker", "deg", "gcd", "mod", "erf", "softmax", "vec", "span", "supp", "prox", "proj", "conv", "Re", "Im",
}
SET_NAMES = {"ℝ", "ℕ", "ℤ", "ℚ", "ℂ", "𝔼", "ℙ"}
SET_LATEX = {r"\mathbb{R}", r"\mathbb{N}", r"\mathbb{Z}", r"\mathbb{Q}", r"\mathbb{C}", r"\mathbb{E}", r"\mathbb{P}"}
ACCENTS = {"^": "hat", "ˆ": "hat", "\u0302": "hat", "~": "tilde", "˜": "tilde", "\u0303": "tilde",
           "¯": "bar", "‾": "bar", "\u0304": "bar", "\u0305": "bar", "→": "vec", "⃗": "vec",
           "˙": "dot", "\u0307": "dot", "¨": "ddot", "\u0308": "ddot", "˘": "breve", "ˇ": "check"}
VARIANT_FONT = {"bold": "mathbf", "bold-italic": "bm", "script": "mathcal", "bold-script": "mathcal",
                "double-struck": "mathbb", "fraktur": "mathfrak", "bold-fraktur": "mathfrak",
                "sans-serif": "mathsf", "bold-sans-serif": "mathsf", "monospace": "mathtt"}
GREEK_FIX = {"lunate epsilon symbol": r"\epsilon", "epsilon": r"\varepsilon", "phi symbol": r"\phi",
             "phi": r"\varphi", "theta symbol": r"\vartheta", "rho symbol": r"\varrho", "pi symbol": r"\varpi",
             "kappa symbol": r"\varkappa", "final sigma": r"\varsigma", "lamda": r"\lambda"}
SPECIAL = {"ℓ": r"\ell", "ℏ": r"\hbar", "ı": r"\imath", "ȷ": r"\jmath", "∅": r"\emptyset", "℘": r"\wp"}
OPS = {"−": "-", "∈": r"\in", "∉": r"\notin", "≤": r"\leq", "≥": r"\geq", "≠": r"\neq", "×": r"\times",
       "⋅": r"\cdot", "∞": r"\infty", "→": r"\to", "∪": r"\cup", "∩": r"\cap", "⊂": r"\subset",
       "⊆": r"\subseteq", "∼": r"\sim", "≈": r"\approx", "±": r"\pm", "∗": "*", "′": "'", "″": "''",
       "⊤": r"\top", "†": r"\dagger", "∘": r"\circ", "⊗": r"\otimes", "⊕": r"\oplus", "∇": r"\nabla",
       "∂": r"\partial", "∑": r"\sum", "∏": r"\prod", "∫": r"\int", "…": r"\dots", "⋯": r"\cdots"}
PRIME_SUP = {"'", "''", "*", r"\star", r"\ast", "+", r"\prime"}
EXPONENT_RE = re.compile(r"^(-?\d+(\.\d+)?|-1|T|\\top|\\mathsf\{T\}|\\mathrm\{T\}|\\dagger|\\intercal|H|\\mathrm\{H\}|"
                         r"\\frac\{\d+\}\{\d+\}|-\\frac\{\d+\}\{\d+\}|\d+/\d+)$")


def kids(node: Tag) -> list[Tag]:
    """Collect the visible element children of a MathML node.

    Parameters
    ----------
    node : Tag
        Parent node.

    Returns
    -------
    list of Tag
        Child elements in source order.
    """
    out = []
    for child in node.children:
        if not isinstance(child, Tag) or child.name in ("annotation", "annotation-xml", "mphantom"):
            continue
        if child.name == "mo" and child.get_text().strip() in INVISIBLE:
            continue
        out.append(child)
    return out


def char_latex(ch: str) -> str:
    """Convert a single identifier character to LaTeX.

    Parameters
    ----------
    ch : str
        Latin, Greek or mathematical alphanumeric character.

    Returns
    -------
    str
        LaTeX spelling of the character.
    """
    if ch in SPECIAL:
        return SPECIAL[ch]
    if ch.isascii():
        return ch
    if not unicodedata.name(ch, "").startswith(("MATHEMATICAL", "GREEK")):
        folded = unicodedata.normalize("NFKC", ch)
        if folded != ch and len(folded) == 1:
            ch = folded  # e.g. OHM SIGN -> GREEK CAPITAL OMEGA, KELVIN SIGN -> K
            if ch.isascii():
                return ch
    name = unicodedata.name(ch, "")
    font = None
    for prefix, cmd in (("MATHEMATICAL BOLD ITALIC ", "bm"), ("MATHEMATICAL BOLD SCRIPT ", "mathcal"),
                        ("MATHEMATICAL BOLD FRAKTUR ", "mathfrak"), ("MATHEMATICAL BOLD ", "mathbf"),
                        ("MATHEMATICAL SCRIPT ", "mathcal"), ("MATHEMATICAL DOUBLE-STRUCK ", "mathbb"),
                        ("MATHEMATICAL FRAKTUR ", "mathfrak"), ("MATHEMATICAL SANS-SERIF ", "mathsf"),
                        ("MATHEMATICAL MONOSPACE ", "mathtt"), ("MATHEMATICAL ITALIC ", None),
                        ("MATHEMATICAL ", None), ("DOUBLE-STRUCK ", "mathbb"), ("SCRIPT ", "mathcal"),
                        ("BLACK-LETTER ", "mathfrak")):
        if name.startswith(prefix):
            font, name = cmd, name[len(prefix):]
            break
    base = ch
    full = unicodedata.name(ch, "")
    m = re.match(r"(?:LATIN )?(SMALL|CAPITAL) (?:LETTER )?([A-Z])$", name)
    if m:
        base = m.group(2) if m.group(1) == "CAPITAL" else m.group(2).lower()
    elif "GREEK" in full or ("MATHEMATICAL" in full and re.match(r"(SMALL|CAPITAL) ", name)):
        words = name.lower().replace("greek ", "")
        cap = "capital" in words
        words = re.sub(r"^(capital|small) (letter )?|^letter ", "", words)
        if words == "lamda":
            words = "lambda"  # Unicode spells it LAMDA
        if words in GREEK_FIX and not cap:  # 7C: capital Phi must stay \Phi, not \varphi
            base = GREEK_FIX[words]
        elif re.fullmatch(r"[a-z]+", words):
            base = "\\" + (words.capitalize() if cap else words)
    return f"\\{font}{{{base}}}" if font else base


def class_variant(node: Tag) -> str:
    """Infer a font from the LaTeXML classes on a node and its descendants.

    Parameters
    ----------
    node : Tag
        MathML element.

    Returns
    -------
    str
        Math variant name, or an empty string.
    """
    classes = list(node.get("class", []))
    for child in node.find_all(True):
        classes += child.get("class", [])
    for c in classes:
        if c.startswith("ltx_mathvariant_"):
            return c[len("ltx_mathvariant_"):]
    cls = " ".join(classes)
    if "ltx_font_bold" in cls:
        return "bold"
    if "ltx_font_mathcaligraphic" in cls or "ltx_font_caligraphic" in cls:
        return "script"
    return ""


def word_latex(text: str, node: Tag | None = None) -> str:
    """Serialize a multi-letter identifier and its font.

    Parameters
    ----------
    text : str
        Identifier text.
    node : Tag or None, optional
        MathML element carrying variant metadata.

    Returns
    -------
    str
        Normalized LaTeX identifier.
    """
    fonts = {char_latex(ch).split("{")[0] for ch in text if not ch.isascii() and char_latex(ch).startswith("\\math")}
    plain = unicodedata.normalize("NFKC", text)
    if len(fonts) == 1:
        return f"{fonts.pop()}{{{plain}}}"
    variant = (node.get("mathvariant", "") or class_variant(node)) if node is not None else ""
    if variant in VARIANT_FONT:
        return f"\\{VARIANT_FONT[variant]}{{{plain}}}"
    return plain


def ident_latex(node: Tag) -> str | None:
    """Read the identifier represented by a MathML token.

    Parameters
    ----------
    node : Tag
        Identifier or text token.

    Returns
    -------
    str or None
        LaTeX identifier if the token denotes a symbol.
    """
    text = node.get_text().strip()
    if not text:
        return None
    variant = node.get("mathvariant", "") or class_variant(node)
    if len(text) > 1:
        return None  # function names / upright labels / words
    if text in SET_NAMES:
        return None
    lat = char_latex(text)
    if lat == text and not text.isascii():
        return None  # non-letter symbol rendered as <mi> (e.g. infinity, empty-set handled in SPECIAL)
    if lat in OPS.values() or not re.search(r"[A-Za-z]", lat):
        return None
    font = VARIANT_FONT.get(variant)
    if font and not lat.startswith("\\math") and not lat.startswith("\\bm"):
        lat = f"\\{font}{{{lat}}}"
    elif variant == "normal" and len(lat) == 1 and lat.isalpha():
        lat = f"\\mathrm{{{lat}}}"
    if lat in SET_LATEX:
        return None
    return lat


def serialize(node: Tag) -> str:
    """Serialize a script subtree in compact LaTeX.

    Parameters
    ----------
    node : Tag
        MathML script node.

    Returns
    -------
    str
        LaTeX representation of the subtree.
    """
    name = node.name
    if name in ("mi", "mtext"):
        text = node.get_text().strip()
        if name == "mtext" and len(text) > 1:
            return f"\\text{{{text}}}"
        if len(text) > 1:
            return word_latex(text, node) if node.get("mathvariant") != "normal" else f"\\mathrm{{{unicodedata.normalize('NFKC', text)}}}"
        lat = ident_latex(node)
        if lat:
            return lat
        lat = char_latex(text)
        font = VARIANT_FONT.get(node.get("mathvariant", "") or class_variant(node))
        if font and len(lat) == 1 and lat.isalpha():
            lat = f"\\{font}{{{lat}}}"  # e.g. L_{\\mathbb{P}}: sets are kept inside scripts
        return lat
    if name == "mn":
        return node.get_text().strip()
    if name == "mo":
        t = node.get_text().strip()
        return OPS.get(t, t)
    parts = [serialize(k) for k in kids(node)]
    if name == "msub" and len(parts) == 2:
        return f"{parts[0]}_{{{parts[1]}}}"
    if name == "msup" and len(parts) == 2:
        if parts[1] and set(parts[1]) == {"'"}:
            return parts[0] + parts[1]  # X' inside scripts, same as at top level
        return f"{parts[0]}^{{{parts[1]}}}"
    if name == "msubsup" and len(parts) == 3:
        return f"{parts[0]}_{{{parts[1]}}}^{{{parts[2]}}}"
    if name in ("mover", "munder") and len(kids(node)) == 2 and accent_of(kids(node)[1]):
        return f"\\{accent_of(kids(node)[1])}{{{serialize(kids(node)[0])}}}"
    if name == "mfrac" and len(parts) == 2:
        return f"\\frac{{{parts[0]}}}{{{parts[1]}}}"
    if name == "msqrt":
        return f"\\sqrt{{{''.join(parts)}}}"
    return "".join(parts)


def accent_of(node: Tag) -> str | None:
    """Look up the command for a MathML accent.

    Parameters
    ----------
    node : Tag
        Over- or under-script node.

    Returns
    -------
    str or None
        Accent command name, if recognized.
    """
    if node.name != "mo":
        return None
    return ACCENTS.get(node.get_text().strip())


def identifier(node: Tag) -> str | None:
    """Read a plain or decorated identifier from a MathML node.

    Parameters
    ----------
    node : Tag
        MathML element.

    Returns
    -------
    str or None
        LaTeX identifier, if recognized.
    """
    while node.name in ("mrow", "mstyle", "mpadded") and len(kids(node)) == 1:
        node = kids(node)[0]
    if node.name in ("mi", "mtext"):
        return ident_latex(node)
    if node.name in ("mover", "munder") and len(kids(node)) == 2:
        base, script = kids(node)
        acc = accent_of(script)
        inner = identifier(base)
        if acc and inner:
            return f"\\{acc}{{{inner}}}"
    return None


def is_name(letters: str) -> bool:
    """Test whether juxtaposed letters form a single name.

    Parameters
    ----------
    letters : str
        Consecutive letters in a MathML row.

    Returns
    -------
    bool
        Whether the letters meet the one-name rule.
    """
    return letters.isascii() and letters.isalpha() and (letters.islower() or letters.isupper())


class Walker:
    """Collect symbols from one equation's MathML trees."""

    def __init__(self, differential_context: bool):
        """Initialize a MathML identifier walker.

        Parameters
        ----------
        differential_context : bool
            Whether the equation contains an integral or derivative cue.
        """
        self.symbols: list[str] = []
        self.skipped: Counter = Counter()
        self.diff = differential_context

    def add(self, sym: str) -> None:
        """Add an identifier in first-occurrence order.

        Parameters
        ----------
        sym : str
            LaTeX identifier to add.
        """
        if sym not in self.symbols:
            self.symbols.append(sym)

    def walk_row(self, children: list[Tag]) -> None:
        """Walk adjacent elements with rules for differentials and letter runs.

        Parameters
        ----------
        children : list of Tag
            Sibling MathML elements in document order.
        """
        children = [c for c in children if not self.is_differential(children, c)]
        i = 0
        while i < len(children):
            node = children[i]
            if node.name == "mi" and len(node.get_text().strip()) == 1:
                j = i
                while j < len(children) and children[j].name == "mi" and len(children[j].get_text().strip()) == 1:
                    j += 1
                run = children[i:j]
                nxt = children[j] if j < len(children) else None
                run_txt = "".join(r.get_text().strip() for r in run)
                if len(run) >= 3 and self.is_detached(nxt) and nxt.name != "msup" and is_name(run_txt):
                    _, sub, sup = self.split_scripts(nxt)  # e.g. D F V + detached _T -> DFV_{T}
                    self.skipped["multi_letter_name"] += 1
                    self.scripted_parts(None, sub, sup, name="".join(char_latex(r.get_text().strip()) for r in run))
                    i = j + 1
                    continue
                if (len(run) >= 2 and nxt is not None and nxt.name in ("msub", "msubsup") and kids(nxt)
                        and kids(nxt)[0].name == "mi" and len(kids(nxt)[0].get_text().strip()) == 1
                        and is_name(run_txt + kids(nxt)[0].get_text().strip())):
                    base, sub, sup = self.split_scripts(nxt)  # a t t_l -> att_{l}
                    self.skipped["multi_letter_name"] += 1
                    letters = "".join(char_latex(r.get_text().strip()) for r in run) + char_latex(base.get_text().strip())
                    self.scripted_parts(None, sub, sup, name=letters)
                    i = j + 1
                    continue
                if nxt is not None and nxt.name in ("msub", "msup", "msubsup") and kids(nxt) \
                        and kids(nxt)[0].name == "mi" and len(kids(nxt)[0].get_text().strip()) == 1 and len(run) >= 2:
                    if len(run) + 1 >= 4:  # e.g. s i z e^2 ("size^2"): a word, scripts walked
                        self.skipped["word_run"] += 1
                        for script in kids(nxt)[1:]:
                            self.walk(script)
                        i = j + 1
                        continue
                opens = nxt is not None and (nxt.get_text().strip().startswith("(")
                                             or (nxt.name == "mrow" and kids(nxt) and kids(nxt)[0].get_text().strip() == "("))
                if len(run) >= 2 and opens:
                    self.skipped["function_name_run"] += 1
                    i = j
                    continue
                if len(run) >= 4:  # e.g. perplexity: a word, not a 4-fold product
                    self.skipped["word_run"] += 1
                    i = j
                    continue
            nxt = children[i + 1] if i + 1 < len(children) else None
            if self.is_detached(nxt) and (identifier(node) or node.name in ("msub", "msup", "msubsup")):
                _, sub, sup = self.split_scripts(nxt)
                self.skipped["detached_script_attached"] += 1
                if identifier(node):
                    self.scripted_parts(node, sub, sup)
                else:  # x_{i} followed by detached ^{2}: combine into one scripted node
                    b0, s0, p0 = self.split_scripts(node)
                    self.scripted_parts(b0, s0 if s0 is not None else sub, p0 if p0 is not None else sup)
                i += 2
                continue
            self.walk(node)
            i += 1

    def is_differential(self, children: list[Tag], node: Tag) -> bool:
        """Check for a differential operator before an identifier.

        Parameters
        ----------
        children : list of Tag
            MathML siblings.
        node : Tag
            Candidate differential token.

        Returns
        -------
        bool
            Whether the token denotes the differential operator.
        """
        if not (self.diff and node.name == "mi" and node.get_text().strip() == "d"):
            return False
        k = children.index(node)
        if k + 1 < len(children):
            follower = children[k + 1]
            if identifier(follower) or follower.name in ("msub", "msup", "msubsup"):
                self.skipped["differential_d"] += 1
                return True
        return False

    @staticmethod
    def split_scripts(node: Tag):
        """Locate the base and optional scripts of a scripted node.

        Parameters
        ----------
        node : Tag
            MathML subscript, superscript, or combined script.

        Returns
        -------
        tuple of Tag or None
            Base, subscript and superscript.
        """
        parts = kids(node)
        base, sub, sup = parts[0], None, None
        if node.name == "msub":
            sub = parts[1]
        elif node.name == "msup":
            sup = parts[1]
        elif len(parts) >= 3:
            sub, sup = parts[1], parts[2]
        return base, sub, sup

    @staticmethod
    def is_detached(node: Tag | None) -> bool:
        """Check if a LaTeXML script has an empty base.

        Parameters
        ----------
        node : Tag or None
            Candidate scripted MathML element.

        Returns
        -------
        bool
            Whether the script belongs to the preceding token.
        """
        return (node is not None and node.name in ("msub", "msup", "msubsup") and len(kids(node)) >= 2
                and not kids(node)[0].get_text().strip())

    def scripted(self, node: Tag) -> None:
        """Process a scripted MathML identifier.

        Parameters
        ----------
        node : Tag
            MathML script element with its base and scripts.
        """
        parts = kids(node)
        if len(parts) < 2:
            return self.walk_row(parts)
        base, sub, sup = self.split_scripts(node)
        return self.scripted_parts(base, sub, sup)

    def scripted_parts(self, base: Tag | None, sub: Tag | None, sup: Tag | None, name: str | None = None) -> None:
        """Collect a symbol and any independent identifiers in its scripts.

        Parameters
        ----------
        base : Tag or None
            Base element if a name was not supplied.
        sub : Tag or None
            Subscript element.
        sup : Tag or None
            Superscript element.
        name : str or None, optional
            Multi-letter base name supplied by the row walker.
        """
        ident = name or identifier(base)
        if ident is None:
            self.walk(base)
            for script in (sub, sup):
                if script is not None and not re.fullmatch(r"[A-Za-z]{3,}", serialize(script)):
                    self.walk(script)
            return
        sup_tex = serialize(sup) if sup is not None else None
        if sup_tex is not None and ident == "e" and sub is None:
            self.skipped["euler_e"] += 1
            return self.walk(sup)
        keep_sup = sup_tex is not None and not EXPONENT_RE.match(sup_tex) and (
            sup_tex in PRIME_SUP or sup_tex.startswith("(")
            or (sub is not None and re.fullmatch(r"[A-Za-z]", sup_tex) is not None))
        symbol = ident
        if sub is not None:
            symbol += f"_{{{serialize(sub)}}}"
        if keep_sup:
            symbol += "'" * sup_tex.count("'") if set(sup_tex) == {"'"} else f"^{{{sup_tex}}}"
        self.add(symbol)
        if sup is not None and not keep_sup:
            if not EXPONENT_RE.match(sup_tex):
                self.walk(sup)
            else:
                self.skipped["exponent"] += 1

    def walk(self, node: Tag) -> None:
        """Dispatch extraction for a MathML node.

        Parameters
        ----------
        node : Tag
            Node to walk.
        """
        name = node.name
        if name in ("mi", "mtext"):
            ident = identifier(node)
            if ident:
                self.add(ident)
            elif len(node.get_text().strip()) > 1:
                self.skipped["function_or_label"] += 1
            return
        if name in ("mn", "mo", "mspace", "none", "mprescripts"):
            return
        if name in ("msub", "msup", "msubsup"):
            return self.scripted(node)
        if name in ("mover", "munder", "munderover"):
            ident = identifier(node)
            if ident:
                return self.add(ident)
            parts = kids(node)
            if len(parts) == 2 and accent_of(parts[1]) and parts[0].name in ("msub", "msup", "msubsup") \
                    and kids(parts[0]) and identifier(kids(parts[0])[0]):
                return self.add(f"\\{accent_of(parts[1])}{{{serialize(parts[0])}}}")
            if parts:
                base_text = parts[0].get_text().strip()
                if parts[0].name == "mo" or base_text in FUNCTIONS:
                    for limit in parts[1:]:
                        self.walk(limit)
                    return
            for part in parts:
                if not accent_of(part):
                    self.walk(part)
            return
        if name == "mmultiscripts":
            parts = kids(node)
            if parts:
                self.walk(parts[0])
            return
        self.walk_row(kids(node))


def presentation_roots(math: Tag) -> list[Tag]:
    """Locate the presentation subtree of a MathML display.

    Parameters
    ----------
    math : Tag
        Math element.

    Returns
    -------
    list of Tag
        Presentation roots in source order.
    """
    sem = math.find("semantics")
    if sem is not None:
        first = kids(sem)
        return first[:1]
    return kids(math)


def extract(maths: list[Tag], latex: str) -> tuple[list[str], Counter]:
    """Extract identifiers from the presentation MathML of one display.

    Parameters
    ----------
    maths : list of Tag
        Math elements belonging to the display.
    latex : str
        Equation TeX used to detect differential context.

    Returns
    -------
    tuple
        First-occurrence symbol list and counts of excluded elements by reason.
    """
    diff = bool(re.search(r"\\int|\\oint|\\frac\{\s*d|\\mathrm\{d\}|\\,\s*d[A-Za-z\\]|\\mathop\{\}\\!\\mathrm\{d\}", latex))
    walker = Walker(diff)
    for math in maths:
        for root in presentation_roots(math):
            walker.walk(root)
    return walker.symbols, walker.skipped


def symbol_audit(sym: str, rec: dict, evidence: list[dict]) -> dict[str, str]:
    """Professor-style audit trail for one symbol.

    Parameters
    ----------
    sym : str
        Symbol name (LaTeX).
    rec : dict
        Symbol record with "papers" and "meanings".
    evidence : list of dict
        Meaning evidence records from PROVENANCE_12.json.

    Returns
    -------
    dict
        Method name -> short result string.
    """
    eqs = rec.get("equations") or []
    found = f"found ${sym}$ in {len(rec['papers'])} paper(s)"
    if eqs:
        found += f", e.g. {', '.join(eqs[:3])}{'…' if len(eqs) > 3 else ''}"
    trail = {"extract_symbols_mathml": found}
    if evidence:
        parts = []
        for ev in evidence[:2]:
            sentence = re.sub(r"\s+", " ", ev.get("evidence", ""))[:160]
            parts.append(f"{ev['paper_id']}: extracted text ''{sentence}'' --> {sym}: {ev['meaning']}"
                         f" ({ev.get('relation', 'pattern')})")
        if len(evidence) > 2:
            parts.append(f"+{len(evidence) - 2} more paper(s)")
        trail["link_symbol_meanings"] = " | ".join(parts)
    else:
        trail["link_symbol_meanings"] = ("no explicit definition pattern (denotes/is the/let/appositive) "
                                         "around a clean mention; meaning left empty, not guessed")
    return trail


def extract_symbols(records: dict[str, EquationRecord], *, source_specific=False) -> dict:
    """Extract equation symbols and index their occurrences.

    Parameters
    ----------
    records : dict
        Common equation records keyed by equation ID.

    Returns
    -------
    dict
        Equations with symbol lists and a corpus-wide symbol index.
    """
    if source_specific:
        from .latex_symbols import collect

    equations, symbols = {}, defaultdict(lambda: {"papers": set(), "equations": []})
    for eid, record in sorted(records.items(), key=lambda item: equation_order(item[0])):
        paper_id = record.paper_id
        rec = record.display()
        trail = dict(rec["audit-trail"])
        if source_specific and record.source_track != "html":
            parsed = collect(record.latex)
            syms, skipped = list(parsed), {}
            method = "extract_symbols_latex"
        else:
            maths = [math_node(f) for f in record.mathml]
            if source_specific:
                maths = [m for m in maths if m is not None]
            syms, skipped = extract(maths, rec["equation"])
            method = "extract_symbols_mathml"
        trail[method] = (f"{len(syms)} symbols: {', '.join(syms[:6])}{'…' if len(syms) > 6 else ''}"
                         if syms else "no symbols with identifier structure")
        if skipped:
            trail["exclude_non_symbols"] = ", ".join(f"{k}={v}" for k, v in sorted(skipped.items()))
        equations[eid] = {"equation": rec["equation"], "name": None, "info": None, "symbols": syms,
                          "equation_labels": rec["equation_labels"], "source": rec["source"],
                          "audit-trail": trail}
        for s in syms:
            symbols[s]["papers"].add(paper_id)
            symbols[s]["equations"].append(eid)

    symbol_out = {s: {"papers": sorted(v["papers"]), "equations": v["equations"], "meanings": []}
                  for s, v in sorted(symbols.items())}
    dataset = {"equations": equations, "symbols": symbol_out}
    return dataset
