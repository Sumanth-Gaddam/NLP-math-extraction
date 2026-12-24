"""Target-specific ownership analysis on recorded placeholder sentences.

Works only on the recorded evidence (placeholder sentence, span, inline LaTeX map).
No parser is required, so results are deterministic and replayable.
"""
import re

MARK = re.compile(r"Zsym(\d+)")
DET = r"(?:(?:the|a|an|our|its|their|this)\s+)?"
PRED = r"(?:denotes?|denoted|represents?|stands? for|refers? to|means?|indicates?|describes?|corresponds? to|is|are|being|be|as)"
PROPERTY = re.compile(r"^(?:(?:a|an|the)\s+)?(?:positive|negative|non-?negative|nonzero|non-zero|real|complex|integer|constant|small|large|finite|bounded|fixed|equal|greater|less|smaller|larger|zero|one|given|known|unknown|arbitrary|sufficiently|chosen|assumed|independent|symmetric|invertible|defined|satisfied|obtained|used)\b(?:\s+(?:than|to|for|by|as|enough))?\s*$", re.I)
COMPARATIVE = re.compile(r"^\s*(?:strictly\s+)?(?:greater|less|smaller|larger|bigger|higher|lower|equal|close|proportional|bounded)\s+(?:than|to|by|from)\b", re.I)
NEG = re.compile(r"\b(?:not|no|never|neither|nor|cannot|isn't|aren't)\b", re.I)
DANGLING = re.compile(r"\b(?:and|or|which|that|of|is|are|to|for|by|with|as|defined as|the|a|an|in|on)\s*$", re.I)


UNARY = {"tilde", "hat", "bar", "mathbf", "mathcal", "bm", "boldsymbol", "mathrm", "vec", "dot", "ddot",
         "widehat", "widetilde", "overline", "mathbb", "mathfrak", "mathscr", "mathsf", "mathit", "check", "breve",
         "underline", "operatorname", "text", "textrm", "mathtt"}
_TOK = re.compile(r"\\[A-Za-z]+|\\.|[{}]|\S")


def _atoms(tokens, i):
    """Return (atom_string, next_index) for one canonical atom starting at i."""
    t = tokens[i]
    if t == "{":
        depth, j, inner = 1, i + 1, []
        while j < len(tokens) and depth:
            if tokens[j] == "{":
                depth += 1
            elif tokens[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            inner.append(tokens[j])
            j += 1
        return "{" + _canon(inner) + "}", j + 1
    if t.startswith("\\") and t[1:] in UNARY and i + 1 < len(tokens):
        arg, j = _atoms(tokens, i + 1)
        if not arg.startswith("{"):
            arg = "{" + arg + "}"
        return t + arg, j
    return t, i + 1


def _canon(tokens):
    out, i = [], 0
    while i < len(tokens):
        t = tokens[i]
        if t in ("_", "^") and i + 1 < len(tokens):
            arg, i = _atoms(tokens, i + 1)
            if not arg.startswith("{"):
                arg = "{" + arg + "}"
            out.append(t + arg)
            continue
        a, i = _atoms(tokens, i)
        out.append(a)
    return "".join(out)


def norm_tex(t):
    """Canonical LaTeX spelling: brace single-atom arguments, drop spacing.
    Notation is preserved: bold, hats, calligraphic letters and indices stay distinct."""
    t = (t or "").strip().strip("$")
    t = re.sub(r"\\[,;:! ]|\\quad|\\qquad|\\left|\\right|\\displaystyle", "", t)
    t = t.replace("\\bm{", "\\boldsymbol{").replace("\\prime", "'")
    t = re.sub(r"\^\{'\}|\^'", "'", t)
    try:
        return _canon(_TOK.findall(t))
    except RecursionError:
        return re.sub(r"\s+", "", t)


def is_target_tex(tex, symbol):
    """Exact identity, or a typed/assigned mention whose leading subject is the symbol."""
    a, s = norm_tex(tex), norm_tex(symbol)
    if not a or not s:
        return False
    if a == s:
        return True
    for sep in ("\\in", "=", "\\coloneqq", ":=", "\\sim", "\\geq", "\\leq", ">", "<", ":", "\\subseteq", "\\subset", "\\to", "\\colon"):
        if a.startswith(s + sep):
            return True
    return False


def markers(sentence):
    """Return (index, start, end) for every formula placeholder."""
    return [(int(m[1]), m.start(), m.end()) for m in MARK.finditer(sentence)]


def target_markers(row):
    """Markers whose recorded inline LaTeX is the exact target symbol."""
    loc = row["locator"]
    sent = loc["placeholder_sentence"]
    inline = loc.get("source_inline_latex", {})
    out = [m for m in markers(sent) if is_target_tex(inline.get(str(m[0]), ""), row["symbol"])]
    return out


def relation(row):
    """Classify the syntactic relation between the target symbol and the phrase span.

    Returns a dict with a relation label and diagnostic fields. Labels, strongest first:
    direct, let, reverse_denoted, apposition_paren, reverse_paren, where, prefix,
    respectively, group, intervening, distant, unresolved.
    """
    loc = row["locator"]
    s = loc["placeholder_sentence"]
    a, b = loc["span_in_formula_placeholder_sentence"]
    tms = target_markers(row)
    allm = markers(s)
    info = {"relation": "unresolved", "gap": 99, "other_markers_between": 0,
            "target_count": len(tms), "markers_in_sentence": len(allm),
            "neg_between": 0, "respectively": int(bool(re.search(r"\brespectively\b", s, re.I)))}
    if not tms:
        return info
    best = None
    for idx, ms, me in tms:
        if me <= a:
            between = s[me:a]
            side = "after"
        elif ms >= b:
            between = s[b:ms]
            side = "before"
        else:
            continue
        others = len(MARK.findall(between))
        gap = len(between.split())
        lab = "distant"
        bt = " ".join(between.split())
        let_ctx = re.search(r"\blet\s*$", s[:ms], re.I)
        if side == "after" and let_ctx and re.fullmatch(r"(?:be|denote|represent)(?:\s+(?:the|a|an|our))?", bt, re.I):
            lab = "let"
        elif side == "after":
            if re.fullmatch(r"(?:,\s*)?(?:which\s+|that\s+)?(?:is\s+|are\s+)?(?:also\s+|here\s+)?" + PRED + r"(?:\s+(?:here|also|then|simply))?(?:\s+(?:the|a|an|our|its|their|this|called|defined as|known as|termed))*", bt, re.I) and others == 0:
                lab = "direct"
            elif re.fullmatch(r"[,(:]\s*(?:i\.e\.,?\s*)?(?:(?:the|a|an)\s*)?", bt, re.I):
                lab = "apposition_paren"
            elif re.fullmatch(r"(?:,\s*)?(?:is|are)\s+(?:called|termed|named|known as|referred to as)(?:\s+(?:the|a|an))?", bt, re.I):
                lab = "direct"
        else:
            if re.fullmatch(r"(?:,\s*)?(?:which\s+)?(?:is\s+|are\s+)?(?:denoted|represented|given|written|indicated|labell?ed)\s+(?:by|as|with)", bt, re.I):
                lab = "reverse_denoted"
            elif bt in ("(", ", (", "( i.e.") :
                lab = "reverse_paren"
            elif bt == "" or re.fullmatch(r",", bt):
                lab = "prefix"
        if lab == "distant" and others:
            lab = "intervening"
        if re.search(r"\bwhere\b|\bwith\b|\bhere\b", s[:min(a, ms)], re.I) and lab in ("direct",):
            lab = "where"
        neg = int(bool(NEG.search(between)))
        cand = (RANK.get(lab, 0), -gap, lab, gap, others, neg)
        if best is None or cand > best:
            best = cand
    if best is None:
        info["relation"] = "overlap"
        return info
    info.update(relation=best[2], gap=best[3], other_markers_between=best[4], neg_between=best[5])
    return info


RANK = {"direct": 9, "where": 9, "let": 8, "reverse_denoted": 8, "apposition_paren": 6,
        "reverse_paren": 6, "prefix": 5, "respectively": 4, "distant": 1, "intervening": 0}
STRONG = {"direct", "where", "let", "reverse_denoted", "apposition_paren", "reverse_paren", "prefix"}


def respectively_assignment(row):
    """For 'X and Y denote A and B, respectively', return True if the span is the
    coordinate at the same ordinal as the target among the subject markers; False if
    it is assigned to a different symbol; None if the construction is absent."""
    s = row["locator"]["placeholder_sentence"]
    if not re.search(r"\brespectively\b", s, re.I):
        return None
    a, b = row["locator"]["span_in_formula_placeholder_sentence"]
    m = re.search(r"((?:Zsym\d+\s*(?:,|and|,\s*and)\s*)+Zsym\d+)\s+(?:denote|represent|are|is|stand for|refer to|be)\s+(.*?)\s*,?\s*respectively", s, re.I)
    if not m:
        return None
    subj = [int(x) for x in re.findall(r"Zsym(\d+)", m[1])]
    objs_start = m.start(2)
    objs = m[2]
    parts, pos = [], objs_start
    for piece in re.split(r"(\s*,\s*and\s+|\s*,\s*|\s+and\s+)", objs):
        if re.fullmatch(r"\s*,\s*and\s+|\s*,\s*|\s+and\s+", piece or ""):
            pos += len(piece)
            continue
        parts.append((pos, pos + len(piece)))
        pos += len(piece)
    inline = row["locator"].get("source_inline_latex", {})
    tgt = [i for i, j in enumerate(subj) if is_target_tex(inline.get(str(j), ""), row["symbol"])]
    if not tgt or len(parts) != len(subj):
        return False if tgt else None
    hit = [i for i, (x, y) in enumerate(parts) if x <= a and b <= y + 1]
    return bool(hit) and hit[0] == tgt[0]


CLAUSE = re.compile(r"\b(?:so that|such that|when|whenever|if|for all|for any|for every|where|until|unless)\b", re.I)
ORDINAL_FRAGMENT = re.compile(r"^\s*(?:\$[^$]*\$|\w)\s*-?\s*th\s*$", re.I)
GENERIC_HEADS = frozenset("""problem solution case representation information result approach example way part
    cases results problems solutions one ones thing things quantity quantities notation term terms
    unique optimal following above same other""".split())


def generic_phrase(phrase):
    """Phrase whose content is only generic heads/modifiers (e.g. 'unique solution')."""
    ws = [w for w in re.findall(r"[A-Za-z]+", re.sub(r"\$[^$]*\$", " ", phrase).lower())
          if w not in ("the", "a", "an", "this", "that", "of")]
    return bool(ws) and all(w in GENERIC_HEADS for w in ws)


def span_quality(phrase):
    """Malformed or non-definitional span indicators."""
    return {
        "dangling": int(bool(DANGLING.search(phrase))),
        "property": int(bool(PROPERTY.match(phrase)) or bool(COMPARATIVE.match(phrase))),
        "negated": int(bool(NEG.search(phrase))),
        "defined_as_tail": int(bool(re.search(r"\bdefined\s+as\b|\bgiven\s+by\b|\bsuch\s+that\b", phrase, re.I))),
        "unbalanced": int(phrase.count("(") != phrase.count(")") or phrase.count("$") % 2 == 1 or phrase.count("{") != phrase.count("}")),
        "math_atoms": phrase.count("$") // 2,
        "starts_math": int(phrase.strip().startswith("$")),
        "numeric_start": int(bool(re.match(r"^\s*\d", phrase))),
        "words": len(re.sub(r"\$[^$]*\$", " M ", phrase).split()),
        "verbal_start": int(bool(re.match(r"^(?:obtained|applied|normalized|normalised|represented|defined|given|used|computed|observe|chosen|assumed|satisfied|denoted|written|called|shown|considered|introduced|described|specified|determined|selected)\b", phrase.strip(), re.I))),
        "clause": int(bool(CLAUSE.search(phrase))),
        "ordinal_fragment": int(bool(ORDINAL_FRAGMENT.match(phrase))),
        "generic": int(generic_phrase(phrase)),
        "capital_start": int(bool(re.match(r"^[A-Z][a-z]+\b", phrase.strip())) and not re.match(r"^[A-Z][a-z]+(?:\s+[A-Z]|’s|'s)", phrase.strip())),
        "citation": int(bool(re.search(r"\b(?:et al|Eq|Fig|Figure|Table|Section|Appendix|Lemma|Theorem|Ref)\b\.?", phrase))),
    }
