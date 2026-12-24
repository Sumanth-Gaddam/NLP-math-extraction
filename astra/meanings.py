"""Extract paper-scoped definitions and explanatory text from local LaTeXML."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

from bs4 import NavigableString, Tag

from .equations import equation_order
from .names import find_name
from .symbols import extract

CITE_RE = re.compile(r"\s*\[\s*\d+(?:\s*[,–-]\s*\d+)*\s*\]")

ABBR_RE = re.compile(r"\b(Eqs|Eq|Figs|Fig|Refs|Ref|Secs|Sec|Thm|Lem|Prop|Def|Alg|App|Tab|cf|vs|resp|e\.g|i\.e|et al)\.")

DOT = "\u2024"

EXTRA_GENERIC = {"type", "types", "kind", "kinds", "form", "forms", "intermediate", "non-zero", "nonzero",
                 "tensor", "tensors", "hyperparameter", "hyperparameters", "item", "items", "thing", "part"}

EXTRA_REJECT = {"uses", "using", "used", "use", "only", "proposed", "propose"}
SEP = (r"(?:\\in(?![A-Za-z])|\\notin|\\subseteq|\\subset(?![A-Za-z])|\\sim(?![A-Za-z])|\\colon|"
       r":=|\\coloneqq|\\triangleq|\\equiv(?![A-Za-z])|:(?!=)|=)")

HEAD_SEP_RE = re.compile(rf"^\s*(.+?)\s*{SEP}\s*\S")

HEAD_FUNC_RE = re.compile(r"^\s*([^()=<>,]+?)\s*(?:\\left)?\((.*)\)\s*$")

LT = r"(?:<|\\leq?(?![A-Za-z])|\\le(?![A-Za-z])|\\leqslant)"

HEAD_BOUND_RE = re.compile(rf"^[^<>=]*?{LT}\s*(.+?)\s*{LT}[^<>=]*$")

PAREN_WORDS_RE = re.compile(r"\s*\((?:[a-z][a-z\-]*)(?:\s+[a-z][a-z\-]*){0,3}\)")

FLOAT_RE = re.compile(r"ltx_float|ltx_listing|ltx_figure|ltx_table|ltx_algorithm|ltx_caption")
EXTRA_PREP = {"along", "around", "about", "within", "without", "among", "amongst", "against", "toward",
              "towards", "beyond", "upon", "inside", "outside", "near", "behind", "below", "above", "throughout"}

EXTRA_VERBS = {"increases", "decreases", "yields", "returns", "outputs", "computes", "minimizes", "maximizes",
               "minimises", "maximises", "satisfies", "induces", "generates", "produces", "gives", "obtains",
               "achieves", "ensures", "requires", "provides", "selects", "assigns", "receives", "sends",
               "updates", "becomes", "remains", "represents", "denotes", "acts", "sets"}

EXTRA_TYPES = {"range", "ranges", "interval", "intervals", "region", "regions", "domain", "preconditions",
                 "precondition", "mapping", "mappings", "family", "collection", "sequence", "tuple", "pair"}

COMPLEXITY_RE = re.compile(r"^\s*\\(?:Theta|Omega|mathcal\{O\}|mathrm\{O\}|operatorname\{O\})\s*(?:\\left|\\big|\\Big)?\s*\(")

BOUND_LEFT_OK = re.compile(r"^\s*-?\s*(?:\d+(?:\.\d+)?|\\infty|\\epsilon|\\delta|[A-Za-z])\s*$")
LEAD_VERBS = {"satisfy", "satisfies", "belong", "belongs", "lie", "lies", "have", "has", "hold", "holds",
              "contain", "contains", "solve", "solves", "follow", "follows", "take", "takes", "admit", "admits",
              "converge", "converges", "obey", "obeys", "fulfil", "fulfill", "fulfills", "fulfils", "depend",
              "depends", "correspond", "corresponds", "attain", "attains", "minimize", "maximize"}

PLURAL_GENERIC = {"coefficients", "subset", "subsets", "estimate", "estimates", "terms", "entries", "weights"}

ED_KEEP = {"speed", "seed", "need", "bed", "red", "feed", "shed", "embed", "bred", "breed"}

UNIT_RE = re.compile(r"^\s*(?:\\(?:mathrm|rm|text|textrm|si|unit)\s*\{[^{}]*\}\s*)+$|^\s*\{\s*\\rm\s+[^{}]*\}\s*$")

SCRIPT_TAIL = re.compile(r"(?:_\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}|_\\?[A-Za-z0-9]|"
                         r"\^\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}|\^\\?[A-Za-z0-9*]|'+)$")

INDEX_OK = re.compile(r"^(?:[A-Za-z]|\\[a-zA-Z]+|\d+)'*$|^[A-Za-z](?:[+-](?:\d+|[A-Za-z]))$|"
                      r"^\(\s*[A-Za-z0-9]+(?:\s*[+-]\s*[A-Za-z0-9]+)?\s*\)$|^(?:[A-Za-z]\s*,\s*)+[A-Za-z]$")

BAD_SUP = {"*", "\\ast", "\\star", "T", "\\top", "\\dagger", "\\dag", "-1", "\\intercal", "H", "+", "-"}

WORD_CMD = re.compile(r"\\(?:text|mathrm|operatorname|rm|textrm|mbox)")
FORMULA_NOUNS = {"condition", "conditions", "constraint", "constraints", "assumption", "inequality", "inequalities",
                 "equation", "equations", "relation", "relations", "identity", "expression", "formula", "requirement",
                 "criterion", "equality", "statement", "estimate"}

REL_IN_ALT = re.compile(r"=|<|>|\\leq?(?![A-Za-z])|\\geq?(?![A-Za-z])|\\le(?![A-Za-z])|\\ge(?![A-Za-z])|\\neq|"
                        r"\\approx|\\ll(?![A-Za-z])|\\gg(?![A-Za-z])|\\sim(?![A-Za-z])")

APPOS_RELS = {"APPOS_PRE", "APPOS_POST", "PAREN", "DENOTED_BY", "POST_PAREN"}

QUALIFIERS = {"initial", "final", "intermediate", "first", "last", "second", "nonzero", "non-zero", "non", "zero",
              "unique", "given", "current", "optimal", "true", "low", "high", "new", "fixed", "arbitrary", "random",
              "specific", "particular", "corresponding", "previous", "next", "same", "general", "certain",
              "estimated", "empirical", "average", "total", "full"}

NON_PATTERN = {"STRUCTURAL", "INHERITED", "MLP_RANKED"}
HEAD_REJECT = {"case", "cases", "fact", "facts", "example", "examples", "setting", "settings", "choice", "choices",
               "instance", "instances", "way", "ways", "claim", "claims", "notation", "scenario", "scenarios",
               "situation", "situations", "assumption", "assumptions", "observation", "observations"}

EVALUATIVE = {"low", "high", "lower", "higher", "small", "large", "smaller", "larger", "much", "very", "good",
              "bad", "better", "worse", "big", "tiny", "huge"}

QUOTES_RE = re.compile(r'[“”"]')

PH = "\u27e6{}\u27e7"                       # ⟦k⟧ placeholder for inline math k
PH_RE = re.compile("\u27e6(\\d+)\u27e7")
WORD = r"[A-Za-z][\w'’\-–]*"
STOP_END = {"of", "in", "and", "with", "by", "to", "from", "for", "on", "at", "over", "as", "where",
            "is", "be", "that", "which", "the", "a", "an", "its", "their", "our", "this", "each", "all",
            "or", "via", "between", "under", "into", "than", "then", "we", "it", "are", "denote", "denotes",
            "defined", "given", "used", "obtained", "written", "computed", "introduced", "called", "shown",
            "respectively", "also", "here", "there"}
PREPOSITIONS = {"of", "on", "in", "to", "for", "from", "with", "by", "at", "over", "into", "onto", "between",
                "under", "via", "that", "which", "who", "whose", "adjacent", "than", "per", "across", "through"}
NOT_NOUN_START = {"more", "most", "less", "least", "following", "same", "such", "other", "above", "below",
                  "previous", "next", "certain", "arbitrary", "is", "are", "be", "and", "or", "of", "in", "to", "that", "which", "where", "if", "then",
                  "we", "it", "this", "these", "for", "with", "by", "as", "so", "such", "not", "also",
                  "given", "defined", "used", "obtained", "computed", "shown", "written", "equal", "equals"}
DETERMINERS = {"the", "a", "an", "our", "its", "their", "this", "these", "those", "each", "every", "any", "some"}
FUNC_REJECT = PREPOSITIONS | {
    "and", "or", "nor", "but", "we", "us", "it", "they", "one", "can", "may", "will", "would", "should", "must",
    "could", "is", "are", "was", "were", "be", "been", "being", "has", "have", "had", "not", "also", "when",
    "where", "while", "since", "if", "such", "thus", "hence", "so", "then", "as", "before", "after", "during",
    "choose", "compute", "re-compute", "recompute", "rewrite", "find", "define", "denote", "use", "obtain", "write",
    "consider", "introduce", "set", "fix", "let", "take", "apply", "get", "see", "note", "vary", "contain",
    "follows", "follow", "assume", "handle", "increment", "try", "tries", "takes", "decide", "decides",
    "executes", "learn", "learns", "equal", "equals", "generated", "tested", "treated", "expressed", "ignored"}
GENERIC = {
    "set", "sets", "function", "functions", "input", "inputs", "output", "outputs", "parameter", "parameters",
    "value", "values", "number", "numbers", "matrix", "matrices", "vector", "vectors", "operator", "operators",
    "term", "terms", "variable", "variables", "constant", "constants", "quantity", "quantities", "element",
    "elements", "point", "points", "index", "indices", "map", "space", "spaces", "case", "notation",
    "superscript", "subscript", "integer", "scalar", "coefficient", "component", "components", "entry",
    "object", "example", "first", "second", "last", "larger", "smaller", "greater", "large", "small", "high",
    "low", "new", "same", "other", "different", "given", "fixed", "random", "single", "specific", "real",
    "positive", "negative", "arbitrary", "certain", "general", "following", "corresponding", "respective"}
COPULA_OK_BEFORE = {"where", "and", "here", "that", "which", "while", "then", "so", "thus", "hence", "with",
                    "if", "also", "now", "finally", "i.e.", "e.g.", "or", "whereas", "since", "because", "when",
                    "moreover", "furthermore", "further", "similarly", "likewise", "namely", "notation", "words"}
CUT_AT = {"which", "that", "where", "when", "while", "since", "if", "such", "because", "so", "thus", "hence"}
SHARED_RE = re.compile("\u27e6\\d+\u27e7\\s*(?:\\(\\s*\u27e6\\d+\u27e7\\s*\\)\\s*)?(?:,\\s*\u27e6\\d+\u27e7\\s*)*"
                       "(?:and|or)\\s+\u27e6\\d+\u27e7\\s*(?:\\(\\s*\u27e6\\d+\u27e7\\s*\\)\\s*)?,?\\s*(?:are|denote|represent)\\b")
ADJ_ONE = {"optimal", "initial", "final", "original", "current", "previous", "total", "true", "estimated",
           "empirical", "normalized", "normalised", "predicted", "observed", "corresponding", "average", "actual",
           "global", "local", "maximal", "minimal", "standard", "optimum", "unknown", "known", "discrete",
           "continuous", "linear", "nonlinear", "constant", "variable", "general", "specific"}
APPOS_LIKE = {"APPOS_PRE", "DENOTED_BY", "PAREN"}
CONNECTOR_START = re.compile(r"^\s*(where|with|here|in which|for|and|note that|that is|i\.e\.|then|thus|hence)\b", re.I)
BIND_ROLES = [
    (r"\\(?:sum|prod|coprod|bigcup|bigcap|bigoplus|bigotimes|bigvee|bigwedge)\s*(?:\\limits|\\nolimits)?\s*_\s*\{?\s*{S}\s*(?:=|\\in|:|,|\}|\\leq|<)",
     {"sum": "summation index", "prod": "product index", "coprod": "coproduct index", "bigcup": "union index",
      "bigcap": "intersection index", "bigoplus": "direct-sum index", "bigotimes": "tensor-product index",
      "bigvee": "join index", "bigwedge": "meet index"}),
    (r"\\(?:arg\s*)?(?:max|min|sup|inf)\s*(?:\\limits)?\s*_\s*\{?\s*{S}\s*(?:\\in|=|\}|:|,|\\sim)", "optimization variable"),
    (r"\\lim(?:inf|sup)?\s*_\s*\{?\s*{S}\s*(?:\\to|\\rightarrow|\\downarrow|\\uparrow)", "limit variable"),
    (r"\\i+nt.*?(?:\\mathrm\{d\}|\\operatorname\{d\}|(?<![A-Za-z\\])d)\s*{S}(?![A-Za-z_^])(?!\s*\()", "integration variable"),
]
REF_HREF_RE = re.compile(r"#(.+)$")
ACRONYM_RE = re.compile(r"\s*\((?:[A-Z][A-Za-z0-9\-]{1,12})\)")
ADVERB_OK = {"family", "assembly", "supply", "anomaly", "poly", "only", "early", "daily"}

# These vocabulary extensions are part of the final rule set.
PREPOSITIONS |= EXTRA_PREP
FUNC_REJECT |= EXTRA_REJECT | EXTRA_PREP | EXTRA_VERBS | LEAD_VERBS
GENERIC |= EXTRA_GENERIC | EXTRA_TYPES | PLURAL_GENERIC
NOT_NOUN_START |= LEAD_VERBS
COPULA_OK_BEFORE -= {"if", "when", "whenever", "unless"}

POST_PAREN_REJECT = FUNC_REJECT - {"of", "in", "on", "to", "for", "from", "with", "by", "at", "over", "between", "per"}
COPULA_STOP = STOP_END | FUNC_REJECT

def canon(tex: str) -> str:
    """Normalize an inline formula for identifier comparison.

    Parameters
    ----------
    tex : str
        LaTeX formula or symbol spelling.

    Returns
    -------
    str
        Normalized comparison key.
    """
    s = tex or ""
    s = re.sub(r"\\(?:bm|boldsymbol|textbf|mathbfit)(?![A-Za-z])", r"\\mathbf", s)
    s = re.sub(r"\\bf(?![A-Za-z])", r"\\mathbf", s)
    s = re.sub(r"\\cal(?![A-Za-z])|\\mathscr(?![A-Za-z])", r"\\mathcal", s)
    s = re.sub(r"\\widetilde(?![A-Za-z])", r"\\tilde", s)
    s = re.sub(r"\\widehat(?![A-Za-z])", r"\\hat", s)
    s = re.sub(r"\\overline(?![A-Za-z])", r"\\bar", s)
    s = re.sub(r"\\(?:mathit|mathnormal|displaystyle|textstyle|left|right)(?![A-Za-z])", "", s)
    s = re.sub(r"\\(?:mathrm|textrm|text|rm)\s*\{([A-Za-z])\}", r"\1", s)
    s = s.replace("\\prime", "'").replace("\\ast", "*").replace("\\star", "*")
    s = re.sub(r"\(\s*\\cdot\s*\)", "", s)
    s = re.sub(r"\\[,;:! ]|~", "", s)
    s = re.sub(r"^\\\{(.*)\\\}$", r"\1", s.strip())           # \{x_k\} set braces
    grp = r"(\{(?:[^{}]|\{[^{}]*\})*\}|\\[A-Za-z]+|.)"
    s = re.sub(r"\^" + grp + r"_" + grp, r"_\2^\1", s)              # x^{a}_{b} -> x_{b}^{a}
    s = re.sub(r"\s+|[{}]", "", s)
    s = s.replace("^'", "'")
    return s


def strip_quotes(text: str) -> str:
    """Remove straight and curly double quotes and collapse whitespace.

    Parameters
    ----------
    text : str
        Paragraph text with placeholders.

    Returns
    -------
    str
        Text with transparent quotation marks.
    """
    return re.sub(r"\s+", " ", QUOTES_RE.sub("", text or "")).strip()


class Paragraph:
    """Text of one HTML paragraph with inline math replaced by placeholders."""

    def __init__(self, node: Tag):
        """Collect the paragraph text and inline math separately.

        Parameters
        ----------
        node : Tag
            LaTeXML paragraph element.
        """
        self.node = node
        self.id = node.get("id")
        self.maths: list[Tag] = []
        parts: list[str] = []
        self._collect(node, parts)
        self.text = ACRONYM_RE.sub("", re.sub(r"\s+", " ", "".join(parts)).strip())
        self.text = strip_quotes(PAREN_WORDS_RE.sub("", CITE_RE.sub("", self.text)))

    def _collect(self, node: Tag, parts: list[str]) -> None:
        """Append text and inline math placeholders in document order.

        Parameters
        ----------
        node : Tag
            Subtree to visit.
        parts : list of str
            Accumulated text and placeholders, updated in place.
        """
        for child in node.children:
            if isinstance(child, NavigableString):
                parts.append(str(child))
            elif isinstance(child, Tag):
                if child.name == "math":
                    parts.append(" " + PH.format(len(self.maths)) + " ")
                    self.maths.append(child)
                elif "ltx_note" in " ".join(child.get("class", [])):
                    continue
                else:
                    self._collect(child, parts)

    def render(self, text: str, limit: int = 120) -> str:
        """Restore inline math placeholders as TeX in dollar delimiters.

        Parameters
        ----------
        text : str
            Text containing indexed math placeholders.
        limit : int, optional
            Maximum number of TeX characters for each placeholder.

        Returns
        -------
        str
            Rendered evidence or context.
        """
        def sub(m):
            """Render one math placeholder.

            Parameters
            ----------
            m : re.Match
                Match containing the math index.

            Returns
            -------
            str
                Dollar-delimited inline LaTeX.
            """
            alt = self.maths[int(m.group(1))].get("alttext", "")
            return "$" + (alt if len(alt) <= limit else alt[:limit] + "…") + "$"
        return re.sub(r"\s+([,.;:)])", r"\1", PH_RE.sub(sub, text)).strip()


def formula_heads(alt: str) -> list[str]:
    """Find candidate head identifiers for an inline formula.

    Parameters
    ----------
    alt : str
        LaTeX alttext of the inline formula.

    Returns
    -------
    list of str
        Candidate heads, with the most specific first.
    """
    a = (alt or "").strip()
    if COMPLEXITY_RE.match(a):
        return []
    heads = []
    for rx in (HEAD_SEP_RE, HEAD_FUNC_RE):
        m = rx.match(a)
        if m and m.group(1).strip():
            heads.append(m.group(1).strip())
    mb = HEAD_BOUND_RE.match(a)
    if mb and mb.group(1).strip():
        left = re.split(LT, a, maxsplit=1)[0]
        if BOUND_LEFT_OK.match(left):
            heads.append(mb.group(1).strip())
    for h in list(heads):
        m = HEAD_FUNC_RE.match(h)
        if m and m.group(1).strip():
            heads.append(m.group(1).strip())
    return [h for h in heads if "," not in h and ":" not in h and "\\big" not in h and not COMPLEXITY_RE.match(h + "(")]


def clean_mention(alt: str, sym: str) -> bool:
    """Check whether an inline formula can define the given identifier.

    Parameters
    ----------
    alt : str
        Inline formula alttext.
    sym : str
        Symbol in LaTeX notation.

    Returns
    -------
    bool
        Whether the symbol matches the formula or one of its accepted heads.
    """
    if UNIT_RE.match(alt or "") and not re.match(r"\\(?:mathrm|rm|text)", sym or ""):
        return False
    cs = canon(sym)
    if COMPLEXITY_RE.match(alt or "") and canon(alt) != cs:
        return False
    if alt and canon(alt) == cs:
        return True
    for h in formula_heads(alt):
        if canon(h) == cs:
            return True
    return False


def extract_mention(maths: list[Tag], latex: str) -> list[str]:
    """Extract identifiers for definition matching from inline math.

    Parameters
    ----------
    maths : list of Tag
        MathML elements for the mention.
    latex : str
        LaTeX alttext of the mention.

    Returns
    -------
    list of str
        Extracted symbols, narrowed to a unique formula head when applicable.
    """
    syms, _ = extract(maths, latex)
    if len(maths) == 1 and len(syms) > 1:
        for h in formula_heads(latex):
            match = [s for s in syms if canon(s) == canon(h)]
            if len(match) == 1:
                return [match[0]]
    return syms


def is_generic(phrase: str) -> bool:
    """Check whether all words are generic type nouns or adjectives.

    Parameters
    ----------
    phrase : str
        Candidate definition phrase.

    Returns
    -------
    bool
        Whether the phrase lacks a distinguishing term.
    """
    return all(w.lower().strip(",.;") in GENERIC for w in phrase.split())


def clean_np(np: str) -> str | None:
    """Trim a noun phrase for use as a definition.

    Parameters
    ----------
    np : str
        Candidate noun phrase.

    Returns
    -------
    str or None
        Trimmed phrase, if it passes the lexical and length checks.
    """
    words = np.split()
    while words and words[-1].lower() in STOP_END:
        words.pop()
    while words and words[0].lower() in {"the", "a", "an", "our", "its", "their", "this"}:
        words.pop(0)
    if not words or words[0].lower() in NOT_NOUN_START or len(words) > 8:
        return None
    phrase = " ".join(words)
    if len(phrase) < 3 or not re.search(r"[a-z]{3}", phrase):
        return None
    while len(words) > 1 and words[-1].lower().endswith("ed") and words[-1].lower() not in ED_KEEP:
        words.pop()
    return " ".join(words)


def sentence_around(text: str, start: int, end: int) -> str:
    """Locate the evidence sentence containing a matched span.

    Parameters
    ----------
    text : str
        Paragraph text with math placeholders.
    start : int
        Start offset of the match.
    end : int
        End offset of the match.

    Returns
    -------
    str
        Enclosing sentence according to the definition pattern boundaries.
    """
    left = max(text.rfind(". ", 0, start), text.rfind("? ", 0, start))
    right = text.find(". ", end)
    return text[left + 2 if left >= 0 else 0: right + 1 if right >= 0 else len(text)].strip()


def _pattern_definitions(par: Paragraph, k: int) -> list[tuple[str, str, str]]:
    """Find definitions using the core lexical patterns.

    Parameters
    ----------
    par : Paragraph
        Source paragraph.
    k : int
        Index of the inline math mention.

    Returns
    -------
    list of tuple
        Relation, meaning and rendered evidence in pattern priority order.
    """
    tok = re.escape(PH.format(k))
    text = par.text
    out = []
    np_long = rf"((?:{WORD}\s+){{0,9}}{WORD})"
    pats = [
        ("COPULA", rf"{tok}\s*,?\s*(?:denotes|denote|represents|represent|stands for|refers to|indicates|is defined as|"
                   rf"is called|is referred to as|is known as|is termed|are referred to as|are called)\s+"
                   rf"(?:the\s+|a\s+|an\s+)?{np_long}"),
        ("WITH_BEING", rf"\bwith\s+{tok}\s+being\s+(?:the\s+|a\s+|an\s+)?{np_long}"),
        ("PAREN", rf"\b(?:[Tt]he|[Aa]n?|[Oo]ur|[Ii]ts|[Tt]heir)\s+((?:{WORD}\s+){{0,4}}{WORD})\s*\(\s*{tok}\s*\)"),
        ("DENOTED_BY", rf"\b(?:[Tt]he|[Aa]n?|[Oo]ur|[Ii]ts|[Tt]heir)\s+((?:{WORD}\s+){{0,5}}{WORD})\s*,?\s*(?:which\s+)?(?:is\s+|are\s+)?"
                       rf"(?:denoted|represented|written)\s+(?:by|as)\s+{tok}(?![\w])"),
        ("COPULA", rf"{tok}\s*,?\s*(?:is|are)\s+(?:the|a|an)\s+{np_long}"),
        ("LET", rf"(?:[Ll]et|[Dd]efine|[Dd]enote(?: by)?)\s+{tok}\s+(?:be|denote|as|by)?\s*(?:the\s+|a\s+|an\s+)?{np_long}"),
        ("APPOS_POST", rf"{tok}\s*,\s*(?:the|a|an|our|its)\s+((?:{WORD}\s+){{0,6}}{WORD})\s*,"),
        ("APPOS_PRE", rf"\b(?:[Tt]he|[Aa]n?|[Oo]ur|[Ii]ts|[Tt]heir)\s+((?:{WORD}\s+){{0,4}}{WORD})\s*{tok}(?!\s*-\s*\w)(?![\w])"),
    ]
    for rel, pat in pats:
        for m in re.finditer(pat, text):
            raw = m.group(1)
            sentence = sentence_around(text, m.start(), m.end())
            if re.search(r"\brespectively\b", sentence, re.I):
                continue
            if rel == "COPULA":
                before = re.sub("\u27e6\\d+\u27e7", " ", text[:m.start()]).rstrip()
                prev = re.search(r"(\S+)$", before)
                if prev and prev.group(1)[-1] not in ",.;:(" and prev.group(1).lower() not in COPULA_OK_BEFORE:
                    continue  # "at each state $x$ is the optimal policy": subject is the larger phrase
            words = raw.split()
            if rel in APPOS_LIKE:
                last_det = max((i for i, w in enumerate(words) if w.lower() in DETERMINERS), default=-1)
                words = words[last_det + 1:]
                low = [w.lower() for w in words]
                if (not words or low[-1] in STOP_END or any(w in FUNC_REJECT for w in low)
                        or any(w.endswith(("-", "–")) for w in words)
                        or any(w.endswith("ly") and len(w) > 4 and w not in ADVERB_OK for w in low)):
                    continue
            else:
                if rel in ("COPULA", "LET", "WITH_BEING"):
                    joined = " ".join(words)
                    joined = re.split(r"\s+and\s+(?=(?:the|a|an|its|their|we|it|one|this|these)\b)", joined)[0]
                    words = joined.split()
                cut = next((i for i, w in enumerate(words) if w.lower() in CUT_AT), None)
                if cut is not None:
                    words = words[:cut]
                if not words or words[0].lower() in FUNC_REJECT:
                    continue
                if rel == "APPOS_POST" and any(w.lower() in FUNC_REJECT for w in words):
                    continue
            phrase = " ".join(words)
            # relational phrase ending right before a symbol: keep the symbol ("class for node $u$")
            after = text[m.start(1) + len(raw):] if rel not in APPOS_LIKE else ""
            tail = re.match("\\s*\u27e6(\\d+)\u27e7", after) if phrase == raw.strip() else None
            if tail and words[-1].lower() not in STOP_END and any(w.lower() in PREPOSITIONS for w in words):
                alt = par.maths[int(tail.group(1))].get("alttext", "")
                if 0 < len(alt) <= 40 and not re.search(r"[=<>,]|\\in\b|\\leq|\\geq", alt):
                    phrase += f" ${alt}$"
            meaning = clean_np(phrase) if "$" not in phrase else phrase.strip()
            if not meaning or is_generic(meaning.split(" $")[0]):
                continue
            if len(meaning.split()) == 1 and meaning.lower() in ADJ_ONE:
                continue  # one-word adjective ("optimal") is not a meaning
            if len(meaning.split()) == 1 and meaning.lower().endswith("ed"):
                continue  # participle adjective ("a normalized $\\Sigma_T$") is not a meaning
            if " and " in meaning and SHARED_RE.search(sentence):
                continue  # "$A$ and $B$ are the predicted and the true label": not separable
            out.append((rel, meaning, par.render(sentence)[:400]))
    return out


def _post_parenthetical_definitions(par: Paragraph, k: int) -> list[tuple[str, str, str]]:
    """Add parenthetical definitions and filter the other pattern matches.

    Parameters
    ----------
    par : Paragraph
        Source paragraph.
    k : int
        Index of the inline math mention.

    Returns
    -------
    list of tuple
        Relation, meaning and evidence in priority order.
    """
    text = par.text
    token = PH.format(k)
    tok = re.escape(token)
    out = []
    mp = re.search(rf"{tok}\s*\(\s*(?:the|a|an)\s+((?:{WORD}\s+){{0,6}}{WORD})\s*\)", text)
    if mp:
        words = mp.group(1).split()
        cut = next((i for i, w in enumerate(words) if w.lower() in CUT_AT), None)
        words = words[:cut] if cut is not None else words
        meaning = clean_np(" ".join(words)) if words else None
        if meaning and not is_generic(meaning) and not any(w.lower() in POST_PAREN_REJECT for w in meaning.split()):
            out.append(("POST_PAREN", meaning, par.render(sentence_around(text, mp.start(), mp.end()))[:400]))
    pos = text.find(token)
    before = PH_RE.sub(" ", text[:pos]).split() if pos >= 0 else []
    prev_word = before[-1].lower() if before else ""
    for rel, meaning, ev in _pattern_definitions(par, k):
        if rel == "APPOS_POST" and prev_word in PREPOSITIONS:
            continue
        if rel in APPOS_LIKE and any(w.lower() in EXTRA_REJECT for w in meaning.split()):
            continue
        if "$" in meaning:
            head, _, tail = meaning.partition(" $")
            if re.search(re.escape("$" + tail) + r"\s*(?:,|and|or)\s*\$", ev):
                words = head.split()
                last_prep = max((i for i, w in enumerate(words) if w.lower() in PREPOSITIONS), default=None)
                words = words[:last_prep] if last_prep else words
                while words and words[-1].lower() in (PREPOSITIONS | {"both", "either"}):
                    words.pop()
                meaning = clean_np(" ".join(words)) if words else None
                if not meaning:
                    continue
        if len(meaning.split()) == 1 and meaning.lower() in GENERIC:
            continue
        if all(meaning != o[1] for o in out):
            out.append((rel, meaning, ev))
    return out


def extend_copula(meaning: str, evidence: str, stop: set[str]) -> str:
    """Extend a definition phrase with a short formula and following noun.

    Parameters
    ----------
    meaning : str
        Current candidate meaning.
    evidence : str
        Rendered evidence sentence.
    stop : set of str
        Words disallowed at the end of the extension.

    Returns
    -------
    str
        Extended or original candidate meaning.
    """
    if "$" in meaning:
        return meaning
    m = re.search(re.escape(meaning) + r"\s*(\$[^$]{1,24}\$)\s+([A-Za-z][\w-]*)", evidence or "")
    if m and m.group(2).lower() not in stop and not m.group(2).lower().endswith("ly"):
        return f"{meaning} {m.group(1)} {m.group(2)}"
    return meaning

def formula_noun_reject(rel: str, meaning: str, alt: str) -> bool:
    """Check whether an appositive names a whole relational formula.

    Parameters
    ----------
    rel : str
        Definition pattern matched.
    meaning : str
        Candidate definition.
    alt : str
        Inline formula alttext.

    Returns
    -------
    bool
        Whether the appositive describes the formula as a whole.
    """
    core = meaning.split(" $")[0].split()
    return bool(core) and rel in APPOS_RELS and core[-1].lower() in FORMULA_NOUNS and bool(REL_IN_ALT.search(alt or ""))


def refine_meaning(meaning: str) -> str | None:
    """E7 + E8: reject discourse heads, strip evaluative adjectives; None if nothing specific remains.

    Parameters
    ----------
    meaning : str
        Candidate meaning (may end with a short $...$ part).

    Returns
    -------
    str or None
        Refined meaning.
    """
    core, sep, rest = (meaning or "").partition(" $")
    words = core.split()
    if not words or words[-1].lower() in HEAD_REJECT:
        return None
    while words and words[0].lower() in EVALUATIVE:
        words.pop(0)
    if not words or is_generic(" ".join(words)):
        return None
    return " ".join(words) + (sep + rest if sep else "")


def definitions_in(par: Paragraph, k: int) -> list[tuple[str, str, str]]:
    """Find and refine explicit definitions for one math mention.

    Parameters
    ----------
    par : Paragraph
        Source paragraph.
    k : int
        Index of the inline math mention.

    Returns
    -------
    list of tuple
        Relation, meaning and evidence ordered by preference.
    """
    alt = par.maths[k].get("alttext", "") if k < len(par.maths) else ""
    out = []
    for rel, meaning, ev in _post_parenthetical_definitions(par, k):
        if rel == "PAREN" and "=" in alt:
            continue
        if rel in APPOS_LIKE and any(w.lower() in EXTRA_VERBS for w in meaning.split()):
            continue
        if formula_noun_reject(rel, meaning, alt):
            continue
        if rel in ("COPULA", "LET", "WITH_BEING"):
            meaning = extend_copula(meaning, ev, COPULA_STOP)
        meaning = refine_meaning(meaning)
        if meaning:
            out.append((rel, meaning, ev))
    return out


def respectively_defs(par: Paragraph) -> dict[int, tuple[str, str, str]]:
    """List alignment: "$a$, $b$ and $c$ are the X, Y and Z, respectively" -> {k: (rel, meaning, evidence)}.

    Parameters
    ----------
    par : Paragraph
        Paragraph with placeholders.

    Returns
    -------
    dict
        Mention index -> definition, only when symbol and phrase counts match exactly.
    """
    out = {}
    text = par.text
    ph = "\u27e6(\\d+)\u27e7"
    lst = rf"({ph}(?:\s*,\s*{ph})*\s*,?\s*(?:and|or)\s*{ph})"
    pat = re.compile(lst + r"\s*,?\s*(?:are|denote|represent|stand for|refer to|are called|are the)\s+(?:the\s+)?"
                     r"([^.;:⟦]{3,160}?)\s*,?\s*respectively")
    for m in pat.finditer(text):
        ks = [int(x) for x in re.findall(ph, m.group(1))]
        phrase = re.sub(r"^the\s+", "", m.group(m.lastindex).strip(), flags=re.I)
        items = [x.strip() for x in re.split(r"\s*,\s*(?:and\s+|or\s+)?|\s+and\s+|\s+or\s+", phrase) if x.strip()]
        items = [re.sub(r"^(?:the|a|an)\s+", "", x, flags=re.I) for x in items]
        if len(items) != len(ks) or len(set(ks)) != len(ks):
            continue
        last = items[-1].split()
        if len(last) >= 2:
            items = [x + " " + last[-1] if len(x.split()) == 1 and x.split()[-1] != last[-1] else x for x in items]
        cleaned = [clean_np(x) for x in items]
        if any(c is None or is_generic(c) or any(w.lower() in FUNC_REJECT for w in c.split()) for c in cleaned):
            continue
        evidence = par.render(sentence_around(text, m.start(), m.end()))[:400]
        for k, c in zip(ks, cleaned):
            out[k] = ("RESPECTIVELY", c, evidence)
    return out


def split_sentences(text: str) -> list[str]:
    """Split context text while protecting common abbreviations.

    Parameters
    ----------
    text : str
        Paragraph text with math placeholders.

    Returns
    -------
    list of str
        Sentences in document order.
    """
    protected = ABBR_RE.sub(lambda match: match.group(1) + DOT, text or "")
    return [x.replace(DOT, ".") for x in re.split("(?<=[.?!])\\s+(?=[A-Z\u27e6$(])", protected.strip()) if x.strip()]


def content_words(text: str) -> int:
    """Count alphabetic words of at least three letters outside math.

    Parameters
    ----------
    text : str
        Paragraph text with math placeholders.

    Returns
    -------
    int
        Number of matching words.
    """
    return len(re.findall(r"[A-Za-z]{3,}", PH_RE.sub(" ", text or "")))

def mentions_symbol(par: Paragraph, sentence: str, symbols: set[str]) -> bool:
    """Check whether a sentence contains a relevant inline symbol.

    Parameters
    ----------
    par : Paragraph
        Source paragraph.
    sentence : str
        Sentence with math placeholders.
    symbols : set of str
        Symbols in the nearby display.

    Returns
    -------
    bool
        Whether one of the symbols has a clean mention in the sentence.
    """
    for k in map(int, PH_RE.findall(sentence)):
        alt = par.maths[k].get("alttext", "")
        if any(clean_mention(alt, s) for s in sorted(symbols)):
            return True
    return False

def bound_role(symbol: str, latex: str) -> str | None:
    """Infer the structural role of a bare bound identifier.

    Parameters
    ----------
    symbol : str
        Symbol to test.
    latex : str
        Equation TeX.

    Returns
    -------
    str or None
        Structural role, if the binding pattern matches.
    """
    if not re.fullmatch(r"[A-Za-z]|\\[a-zA-Z]+", symbol):
        return None
    sym = re.escape(symbol) + (r"(?![A-Za-z])" if symbol.startswith("\\") else r"(?![A-Za-z0-9])")
    for pattern, role in BIND_ROLES:
        m = re.search(pattern.replace("{S}", sym), latex or "", re.S)
        if m:
            if isinstance(role, dict):
                op = re.match(r"\\(\w+)", m.group(0)).group(1)
                return role.get(op, "summation index")
            return role
    return None


def in_float(node) -> bool:
    """Check for an enclosing LaTeXML float.

    Parameters
    ----------
    node : Tag or None
        Node whose ancestors are inspected.

    Returns
    -------
    bool
        Whether a figure, table, caption, listing or algorithm encloses the node.
    """
    return node is not None and node.find_parent(class_=FLOAT_RE) is not None


def equation_context(table: Tag | None) -> tuple[Tag | None, Tag | None]:
    """Find the nearby paragraph nodes for a display.

    Parameters
    ----------
    table : Tag or None
        LaTeXML display table.

    Returns
    -------
    tuple of Tag or None
        Previous and next paragraphs after applying the float rule.
    """
    if table is None:
        return None, None
    prev = table.find_previous("p", class_="ltx_p")
    nxt = table.find_next("p", class_="ltx_p")
    if in_float(table):
        return prev, nxt
    for _ in range(5):
        if prev is not None and in_float(prev):
            prev = prev.find_previous("p", class_="ltx_p")
        if nxt is not None and in_float(nxt):
            nxt = nxt.find_next("p", class_="ltx_p")
    return prev, nxt


def extract_meanings(data: dict, records: dict, corpora: dict, *, mention_parser=None) -> tuple[dict, dict]:
    """Collect equation context, initial names and paper-scoped meanings.

    Parameters
    ----------
    data : dict
        Dataset with equations and their extracted symbols.
    records : dict
        Common equation evidence by ID.
    corpora : dict
        Common text evidence by paper.

    Returns
    -------
    tuple of dict
        Dataset with text and meanings, and equation and meaning provenance.
    """
    by_paper = defaultdict(list)
    for eid in sorted(data["equations"], key=equation_order):
        by_paper[eid.rsplit("-", 1)[0]].append(eid)

    equations, provenance = {}, {}
    meanings = defaultdict(list)          # symbol -> list of paper-scoped meaning records
    for paper_id in sorted(by_paper):
        corpus = corpora[paper_id]
        pars = [p for p in corpus.paragraphs if p.use_for_meanings]
        href_pars = defaultdict(list)
        for par in pars:
            for href in par.links:
                hm = REF_HREF_RE.search(href)
                if hm:
                    href_pars[hm.group(1)].append(par)
        resp_by_par = {id(par): respectively_defs(par) for par in pars}
        mentions = defaultdict(list)       # symbol -> [(paragraph, k)]
        paper_syms = {s for eid in by_paper[paper_id] for s in data["equations"][eid]["symbols"]}
        canon_syms = defaultdict(list)
        if mention_parser is not None:
            for symbol in sorted(paper_syms):
                canon_syms[canon(symbol)].append(symbol)
        for par in pars:
            if mention_parser is None:
                inline = [(math.get("alttext", ""), extract_mention([math], math.get("alttext", "")))
                          for math in par.maths]
            else:
                inline = [(item.latex, mention_parser(item.latex)) for item in par.inline]
            for k, (alt, syms) in enumerate(inline):
                if len(syms) == 1 and clean_mention(alt, syms[0]):
                    keys = [syms[0]] if mention_parser is None else canon_syms[canon(syms[0])]
                    for key in keys:
                        mentions[key].append((par, k))
        local_def: dict[str, dict] = {}
        for eid in by_paper[paper_id]:
            rec = data["equations"][eid]
            record = records[eid]
            pb, pa = [corpus.paragraphs[i] if i is not None else None
                      for i in record.context_paragraphs]
            symset = set(rec["symbols"])
            labels = [str(x) for x in (rec.get("equation_labels") or [])]
            lead_sents = split_sentences(pb.text) if pb else []
            lead = lead_sents[-1] if lead_sents else ""
            n_lead = 1 if lead else 0
            if lead and content_words(lead) < 5 and len(lead_sents) >= 2:
                lead = lead_sents[-2] + " " + lead
                n_lead = 2
            follow_sents = []
            if pa:
                fs = split_sentences(pa.text)
                for j, sent in enumerate(fs[:3]):
                    cites = any(f"({lab})" in sent for lab in labels)
                    if (j == 0 and CONNECTOR_START.match(sent)) or cites or mentions_symbol(pa, sent, symset):
                        follow_sents.append(sent)
                    elif j > 0 or not follow_sents:
                        if j == 0:
                            continue
                        break
                    if len(follow_sents) == 2:
                        break
            follow = " ".join(follow_sents)
            anchors = record.anchors
            ref_sents, seen_par = [], {id(pb), id(pa)}
            for anchor in sorted(anchors):
                for rp in href_pars.get(anchor, []):
                    if id(rp) in seen_par or len(ref_sents) >= 2:
                        continue
                    seen_par.add(id(rp))
                    sents = split_sentences(rp.text)
                    hit = next((x for x in sents if any(f"({lab})" in x for lab in labels)), None)
                    if hit is None and sents:
                        hit = next((x for x in sents if re.search(r"\b(?:Eq|Eqs|Equation|eq)\b\.?", x)), sents[0])
                    if hit:
                        ref_sents.append((rp, hit))
            name_src = lead_sents[-1] if lead_sents else ""
            name = None
            if name_src and not CONNECTOR_START.match(name_src):
                name = find_name(name_src)
                if name and re.search(r"\b(?:denotes?|represents?|is|are|stands for|be)\s+(?:the\s+|an?\s+|our\s+)?"
                                      + re.escape(name.split()[0]), name_src):
                    name = None   # "L denotes the training loss": a symbol meaning, not an equation name
            if name is None:
                for rp, hit in ref_sents:
                    name = find_name(hit) if not CONNECTOR_START.match(hit) else None
                    if name:
                        break
            info_parts = [pb.render(lead)[:400] if lead else "", pa.render(follow)[:500] if follow else ""]
            info_parts += [rp.render(hit)[:300] for rp, hit in ref_sents]
            info = " … ".join(p for p in info_parts if p) or None
            # symbol meanings: local context first
            defined = 0
            for sym in rec["symbols"]:
                if sym in local_def:
                    defined += 1
                    continue
                for par in [p for p in (pa, pb) if p]:
                    for (mp, k) in mentions.get(sym, []):
                        if mp is par:
                            hits = definitions_in(par, k)
                            if not hits and k in resp_by_par[id(par)]:
                                hits = [resp_by_par[id(par)][k]]
                            if hits:
                                rel, meaning, ev = hits[0]
                                local_def[sym] = {"paper_id": paper_id, "meaning": meaning, "relation": rel,
                                                  "scope": "equation_context", "evidence": ev,
                                                  "html_paragraph": par.id, "equation": eid}
                                break
                    if sym in local_def:
                        break
                defined += sym in local_def
            trail = dict(rec["audit-trail"])
            trail["extract_name"] = f"explicit construction: '{name}'" if name else "no explicit name construction"
            trail["extract_info"] = (f"lead-in {n_lead} sent. + following {len(follow_sents)} sent. + "
                                     f"{len(ref_sents)} referencing sent., {len(info or '')} chars"
                                     if info else "no explanatory text found next to or referencing the equation")
            trail["rule_based_pipeline"] = ("deterministic: BeautifulSoup/lxml MathML parsing and regex text patterns; "
                                            "no LLM prompting, no external API")
            if record.source_track != "html":
                trail["rule_based_pipeline"] = (f"deterministic: {record.source_track} extraction, presentation MathML "
                                                "and regex text patterns; no LLM prompting, no external API")
            trail["link_symbol_meanings"] = f"{defined} of {len(rec['symbols'])} symbols defined in equation context"
            equations[eid] = {"equation": rec["equation"], "name": name, "info": info,
                              "symbols": rec["symbols"], "audit-trail": trail}
            provenance[eid] = {**rec["source"], "equation_labels": rec.get("equation_labels"),
                               "context_paragraphs": [p.id for p in (pb, pa) if p]}
        # paper-wide fallback for symbols not defined near their equations
        for sym in sorted(paper_syms):
            if sym in local_def:
                meanings[sym].append(local_def[sym])
                continue
            found = None
            for (par, k) in mentions.get(sym, []):
                hits = definitions_in(par, k)
                if not hits and k in resp_by_par[id(par)]:
                    hits = [resp_by_par[id(par)][k]]
                if hits:
                    rel, meaning, ev = hits[0]
                    found = {"paper_id": paper_id, "meaning": meaning, "relation": rel, "scope": "paper",
                             "evidence": ev, "html_paragraph": par.id, "equation": None}
                    break
            if not found:
                occ = [e for e in by_paper[paper_id] if sym in data["equations"][e]["symbols"]]
                roles = [bound_role(sym, data["equations"][e]["equation"]) for e in occ]
                if occ and all(roles):
                    role = Counter(roles).most_common(1)[0][0]
                    found = {"paper_id": paper_id, "meaning": role, "relation": "STRUCTURAL", "scope": "structural",
                             "evidence": f"bound as {role} in {occ[0]}" + (f" (+{len(occ) - 1} more)" if len(occ) > 1 else ""),
                             "html_paragraph": None, "equation": occ[0]}
            if found:
                meanings[sym].append(found)

    symbols = {}
    for sym, rec in sorted(data["symbols"].items()):
        ms = meanings.get(sym, [])
        symbols[sym] = {"meanings": [{"paper_id": m["paper_id"], "meaning": m["meaning"]} for m in ms],
                        "papers": rec["papers"]}
    # The archive orders these keys by first discovery in the paper traversal.
    meaning_evidence = dict(sorted(meanings.items(), key=lambda item: (item[1][0]["paper_id"], item[0])))
    return {"equations": equations, "symbols": symbols}, {
        "equations": provenance, "meaning_evidence": meaning_evidence
    }


def strip_math(text: str) -> str:
    """Replace dollar-delimited inline math with spaces.

    Parameters
    ----------
    text : str
        Rendered text.

    Returns
    -------
    str
        Text with inline math removed.
    """
    return re.sub(r"\$[^$]*\$", " ", text or "")

def rendered_content_words(text: str) -> int:
    """Count alphabetic words of at least three letters in rendered prose.

    Parameters
    ----------
    text : str
        Text that may contain dollar-delimited math.

    Returns
    -------
    int
        Number of matching words outside inline math.
    """
    return len(re.findall(r"[A-Za-z]{3,}", strip_math(text)))


def refine_info(ds: dict, pv: dict, corpora: dict) -> None:
    """Trim connector-only segments and extend short equation explanations in place.

    Parameters
    ----------
    ds : dict
        Dataset whose equation explanations and audit trails are updated.
    pv : dict
        Provenance with the source context paragraph IDs.
    corpora : dict
        Common text evidence by paper.
    """
    for eid, rec in sorted(ds["equations"].items(), key=lambda item: equation_order(item[0])):
        trail = rec["audit-trail"]
        n_lead = int((re.search(r"lead-in (\d) sent", trail.get("extract_info", "")) or [0, 0])[1])
        segments = (rec.get("info") or "").split(" … ") if rec.get("info") else []
        lead = segments[0] if n_lead and segments else ""
        if rec.get("name") and not lead:
            trail["extract_name"] = (
                f"rejected '{rec['name']}': not the closing phrase of the lead-in sentence (rule N1)"
            )
            rec["name"] = None
        kept = [s for i, s in enumerate(segments) if i == 0 or rendered_content_words(s) >= 2]
        if rendered_content_words(" ".join(kept)) < 6:
            paper = eid.rsplit("-", 1)[0]
            ctx = pv["equations"].get(eid, {}).get("context_paragraphs") or []
            if n_lead and ctx:
                corpus = corpora[paper]
                index = corpus.previous_paragraph.get(ctx[0] or "")
                if index is not None:
                    par = corpus.paragraphs[index]
                    sents = split_sentences(par.text)[-2:]
                    if sents:
                        kept = [par.render(" ".join(sents))[:400]] + kept
                        trail["extract_info"] += "; +2 sent. of the preceding paragraph (rule I2)"
        new_info = " … ".join(s for s in kept if s.strip()) or None
        if new_info != rec.get("info"):
            rec["info"] = new_info


def script_ok(tail: str) -> bool:
    """Check whether a trailing script represents an index.

    Parameters
    ----------
    tail : str
        Trailing script or prime marks in LaTeX.

    Returns
    -------
    bool
        Whether the script qualifies for meaning inheritance.
    """
    if set(tail) == {"'"}:
        return True
    kind, content = tail[0], tail[1:]
    if content.startswith("{") and content.endswith("}"):
        content = content[1:-1]
    content = content.strip()
    if not content or WORD_CMD.search(content):
        return False
    if kind == "^" and content in BAD_SUP:
        return False
    return INDEX_OK.match(content) is not None

def inheritable_base(sym: str, known: dict) -> str | None:
    """Find the closest explicitly defined base of an indexed symbol.

    Parameters
    ----------
    sym : str
        Indexed LaTeX identifier.
    known : dict
        Explicitly defined identifiers in the current paper.

    Returns
    -------
    str or None
        Nearest known base reachable through eligible scripts.
    """
    cur = sym
    while True:
        m = SCRIPT_TAIL.search(cur or "")
        if not m or m.start() == 0:
            return None
        base = cur[:m.start()]
        if base.count("{") != base.count("}") or not script_ok(cur[m.start():]):
            return None
        if base in known:
            return base
        cur = base


def base_meaning(meaning: str) -> str | None:
    """Trim leading qualifiers before using a definition as a base meaning.

    Parameters
    ----------
    meaning : str
        Explicit definition of a potential base symbol.

    Returns
    -------
    str or None
        Trimmed definition, if it contains specific words.
    """
    words = re.sub(r"\$[^$]*\$", " ", meaning or "").split()
    while words and words[0].lower() in QUALIFIERS:
        words.pop(0)
    text = " ".join(words)
    if not words or is_generic(text):
        return None
    return text


def inherit_meanings(ds: dict, pv: dict) -> None:
    """Fill undefined indexed symbols using explicit definitions in the same paper.

    Parameters
    ----------
    ds : dict
        Dataset whose symbol meanings are updated in place.
    pv : dict
        Provenance whose meaning evidence is updated in place.
    """
    ev = pv.setdefault("meaning_evidence", {})
    own = defaultdict(dict)
    for sym, items in sorted(ev.items()):
        for it in items:
            if it.get("relation") in NON_PATTERN | {"LR_RANKED"}:
                continue
            b = base_meaning(it["meaning"])
            if b and sym not in own[it["paper_id"]]:
                own[it["paper_id"]][sym] = b
    for sym, rec in sorted(ds["symbols"].items()):
        have = {m["paper_id"] for m in rec.get("meanings", [])}
        for paper in rec.get("papers", []):
            if paper in have:
                continue
            base = inheritable_base(sym, own[paper])
            if not base:
                continue
            meaning = f"instance of {own[paper][base]} (inherited from ${base}$)"
            rec.setdefault("meanings", []).append({"paper_id": paper, "meaning": meaning})
            ev.setdefault(sym, []).append({"paper_id": paper, "meaning": meaning, "relation": "INHERITED",
                                           "scope": "base_symbol_index_script", "html_paragraph": None, "equation": None,
                                           "evidence": f"base symbol ${base}$ is defined as '{own[paper][base]}' in the same paper"})
