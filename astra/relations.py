"""Score equation pairs and select the corpus relation examples."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from bs4 import Tag


COMPONENTS = ("tuple_raw", "tuple_unified", "tuple_tfidf", "symbol", "text")
INVISIBLE = {"\u2061", "\u2062", "\u2063", "\u2064", "\u200b", ""}
SCRIPT = {"msub": ("b",), "msup": ("a",), "msubsup": ("b", "a"), "munder": ("u",), "mover": ("o",),
          "munderover": ("u", "o")}
RELATIONS = {"∉": "notin", "=": "=", "<": "<", ">": ">", "≤": "<=", "⩽": "<=", "≥": ">=", "⩾": ">=", "≠": "!=",
             "≈": "~", "≡": "==", "∝": "prop", "⊂": "sub", "⊆": "sube", "∈": "in", "→": "to", "≔": ":=", ":=": ":="}
OPPOSITE = {("<", ">="), (">=", "<"), (">", "<="), ("<=", ">"), ("=", "!="), ("!=", "="), ("in", "notin"), ("notin", "in")}
REL_TOKENS = {"=", "<", ">", "<=", ">=", "!=", "in", "notin"}
SIGN_TOKENS = {"+", "−", "-", "±", "∓"}
STOP = set("""a an the of in on to for from with by at as is are be been was were this that these those which
where when while and or not we our it its their there here then than such can may will would also using use
used given let denote denotes defined define where respectively each all any some into over under between via
following follows obtain obtained equation equations eq eqs where thus hence therefore since""".split())


def kids(node: Tag) -> list[Tag]:
    """Collect children that contribute to the symbol layout tree.

    Parameters
    ----------
    node : Tag
        Parent MathML node.

    Returns
    -------
    list of Tag
        Visible element children in source order.
    """
    out = []
    for c in node.children:
        if not isinstance(c, Tag) or c.name in ("annotation", "annotation-xml", "mphantom", "none", "mprescripts"):
            continue
        if c.name == "mo" and c.get_text().strip() in INVISIBLE:
            continue
        out.append(c)
    return out


def atom(tok: str, unified: str) -> dict:
    """Create an atom in the symbol layout tree.

    Parameters
    ----------
    tok : str
        Raw token label.
    unified : str
        Normalized label used for variable-independent comparison.

    Returns
    -------
    dict
        Atom with raw and unified labels and an empty child map.
    """
    return {"tok": tok, "uni": unified, "kids": {}}


def empty_base(node: Tag) -> bool:
    """Detect an unparsed script with an empty base.

    Parameters
    ----------
    node : Tag
        MathML node to test.

    Returns
    -------
    bool
        Whether the script attaches to the preceding atom.
    """
    k = kids(node)
    return node.name in SCRIPT and len(k) >= 2 and not k[0].get_text().strip()


def baseline(node: Tag) -> list[dict]:
    """Convert a MathML subtree into baseline atoms and spatial children.

    Parameters
    ----------
    node : Tag
        Root of the MathML subtree.

    Returns
    -------
    list of dict
        Ordered atoms on the baseline.
    """
    name = node.name
    if name in ("mi", "mn", "mo", "mtext", "ms"):
        text = node.get_text().strip()
        if not text or text in INVISIBLE:
            return []
        variant = node.get("mathvariant", "")
        if name == "mi":
            tok = f"{variant}:{text}" if variant and variant != "italic" else text
            uni = "F" if len(text) > 1 else "V"           # multi-letter mi = function name (sin, max)
            if len(text) > 1:
                uni = "F:" + text
            return [atom(tok, uni)]
        if name == "mn":
            return [atom(text, "N")]
        if name == "mo":
            return [atom(text, RELATIONS.get(text, text))]
        return [atom("T:" + text[:20], "T")]
    if name == "semantics":
        k = kids(node)
        return baseline(k[0]) if k else []
    if name in SCRIPT:
        k = kids(node)
        if not k:
            return []
        base = baseline(k[0]) or [atom("∅", "∅")]
        for rel, sub in zip(SCRIPT[name], k[1:]):
            base[-1]["kids"].setdefault(rel, []).extend(baseline(sub))
        return base
    if name == "mfrac":
        k = kids(node)
        a = atom("FRAC", "FRAC")
        if len(k) == 2:
            a["kids"]["num"], a["kids"]["den"] = baseline(k[0]), baseline(k[1])
        return [a]
    if name in ("msqrt", "mroot"):
        k = kids(node)
        a = atom("ROOT", "ROOT")
        if name == "mroot" and len(k) == 2:
            a["kids"]["w"], a["kids"]["idx"] = baseline(k[0]), baseline(k[1])
        else:
            a["kids"]["w"] = [x for c in k for x in baseline(c)]
        return [a]
    if name == "mtable":
        a = atom("TABLE", "TABLE")
        cells = []
        for row in node.find_all("mtr", recursive=False) or node.find_all("mtr"):
            for cell in row.find_all("mtd", recursive=False):
                cells.extend(x for c in kids(cell) for x in baseline(c))
                cells.append(atom("&", "&"))
            cells.append(atom("ROW", "ROW"))
        a["kids"]["w"] = cells
        return [a]
    out: list[dict] = []
    for c in kids(node):
        if empty_base(c) and out:
            for rel, sub in zip(SCRIPT[c.name], kids(c)[1:]):
                out[-1]["kids"].setdefault(rel, []).extend(baseline(sub))
            continue
        out.extend(baseline(c))
    return out


def tuples(atoms: list[dict], key: str, out: Counter, rel_mask: bool = False, sign_mask: bool = False) -> Counter:
    """Accumulate Tangent-style symbol-layout tuples with a window of two.

    Parameters
    ----------
    atoms : list of dict
        Atoms of the current baseline.
    key : str
        Field containing raw or unified token labels.
    out : Counter
        Tuple counts, updated in place.
    rel_mask : bool, optional
        Replace relation operators with a shared label.
    sign_mask : bool, optional
        Replace sign operators with a shared label.

    Returns
    -------
    Counter
        Updated symbol-layout pair counts.
    """
    def lab(a):
        """Read an atom label with the selected operator masks.

        Parameters
        ----------
        a : dict
            Atom to label.

        Returns
        -------
        str
            Raw, unified, or masked atom label.
        """
        t = a[key]
        if rel_mask and a["uni"] in REL_TOKENS:
            return "REL"
        if sign_mask and a["uni"] in SIGN_TOKENS:
            return "SIGN"
        return t
    for i, a in enumerate(atoms):
        if i + 1 < len(atoms):
            out[(lab(a), lab(atoms[i + 1]), "n")] += 1
        if i + 2 < len(atoms):
            out[(lab(a), lab(atoms[i + 2]), "nn")] += 1
        for rel, child in sorted(a["kids"].items()):
            if child:
                out[(lab(a), lab(child[0]), rel)] += 1
                if len(child) > 1:
                    out[(lab(a), lab(child[1]), rel + "n")] += 1
                tuples(child, key, out, rel_mask, sign_mask)
    if len(atoms) == 1 and not atoms[0]["kids"]:
        out[(lab(atoms[0]), "", "single")] += 1
    return out


def dice(a: Counter, b: Counter) -> float:
    """Compute Dice overlap for tuple multisets.

    Parameters
    ----------
    a : Counter
        First multiset.
    b : Counter
        Second multiset.

    Returns
    -------
    float
        Overlap coefficient, zero if either multiset is empty.
    """
    na, nb = a.total(), b.total()
    if not na or not nb:
        return 0.0
    return 2.0 * (a & b).total() / (na + nb)


def all_tokens(atoms: list[dict], keep: set[str]) -> Counter:
    """Count selected unified tokens throughout the tree.

    Parameters
    ----------
    atoms : list of dict
        Baseline atoms and their children.
    keep : set of str
        Tokens to count.

    Returns
    -------
    Counter
        Occurrences of the requested labels.
    """
    out = Counter()
    for a in atoms:
        if a["uni"] in keep:
            out[a["uni"]] += 1
        for _, child in sorted(a["kids"].items()):
            out.update(all_tokens(child, keep))
    return out


def lhs(atoms: list[dict]) -> Counter:
    """Compute raw layout tuples for a left-hand side.

    Parameters
    ----------
    atoms : list of dict
        Baseline atoms.

    Returns
    -------
    Counter
        Tuple counts before the first top-level relation.
    """
    for i, a in enumerate(atoms):
        if a["uni"] in REL_TOKENS:
            return tuples(atoms[:i], "tok", Counter()) if i else Counter()
    return Counter()


def tfidf_tuples(bags: dict[str, Counter]) -> dict[str, dict]:
    """Build L2-normalized TF-IDF vectors of layout tuples.

    Parameters
    ----------
    bags : dict
        Multisets of layout tuples by equation ID.

    Returns
    -------
    dict
        Sparse tuple vectors by equation ID.
    """
    df = Counter(t for _, bag in sorted(bags.items()) for t in bag)
    n = len(bags)
    out = {}
    for k, bag in sorted(bags.items()):
        v = {t: (1 + math.log(c)) * math.log((1 + n) / (1 + df[t])) for t, c in bag.items()}
        norm = math.sqrt(sum(x * x for _, x in sorted(v.items()))) or 1.0
        out[k] = {t: x / norm for t, x in v.items()}
    return out


def opposition(fa: dict, fb: dict) -> str | None:
    """Detect a relation reversal or a sign reversal on a matching left-hand side.

    Parameters
    ----------
    fa : dict
        First equation's structural features.
    fb : dict
        Second equation's structural features.

    Returns
    -------
    str or None
        Detected type of opposition.
    """
    ra, rb = all_tokens(fa["atoms"], REL_TOKENS), all_tokens(fb["atoms"], REL_TOKENS)
    if ra != rb and ra.total() == rb.total():
        diff_a, diff_b = ra - rb, rb - ra
        if diff_a.total() == 1 and (sorted(diff_a)[0], sorted(diff_b)[0]) in OPPOSITE:
            ma = tuples(fa["atoms"], "tok", Counter(), rel_mask=True)
            mb = tuples(fb["atoms"], "tok", Counter(), rel_mask=True)
            if dice(ma, mb) >= 0.85:
                return "relation_flip"
    sa, sb = all_tokens(fa["atoms"], SIGN_TOKENS), all_tokens(fb["atoms"], SIGN_TOKENS)
    if sa != sb and sa.total() == sb.total() and (sa - sb).total() == 1:
        la, lb = lhs(fa["atoms"]), lhs(fb["atoms"])
        if la and la == lb:
            ma = tuples(fa["atoms"], "tok", Counter(), sign_mask=True)
            mb = tuples(fb["atoms"], "tok", Counter(), sign_mask=True)
            if dice(ma, mb) >= 0.95:
                return "sign_flip_same_lhs"
    return None


# ------------------------------------------------------------------ text
def words(text: str) -> list[str]:
    """Tokenize equation context for relation scoring.

    Parameters
    ----------
    text : str
        Names, meanings, or explanatory prose.

    Returns
    -------
    list of str
        Lowercase content words outside inline math.
    """
    text = re.sub(r"\$[^$]*\$", " ", text or "")
    return [w for w in re.findall(r"[a-z][a-z\-]{2,}", text.lower()) if w not in STOP]


def tfidf(docs: dict[str, list[str]]) -> dict[str, dict[str, float]]:
    """Build L2-normalized TF-IDF vectors of text.

    Parameters
    ----------
    docs : dict
        Token lists by equation ID.

    Returns
    -------
    dict
        Sparse term vectors by equation ID.
    """
    df = Counter(w for _, toks in sorted(docs.items()) for w in sorted(set(toks)))
    n = len(docs)
    vecs = {}
    for k, toks in sorted(docs.items()):
        tf = Counter(toks)
        v = {w: (1 + math.log(c)) * math.log((1 + n) / (1 + df[w])) for w, c in sorted(tf.items())}
        norm = math.sqrt(sum(x * x for _, x in sorted(v.items()))) or 1.0
        vecs[k] = {w: x / norm for w, x in sorted(v.items())}
    return vecs


def cosine(a: dict, b: dict) -> float:
    """Compute the dot product of two normalized sparse vectors.

    Parameters
    ----------
    a : dict
        First normalized vector.
    b : dict
        Second normalized vector.

    Returns
    -------
    float
        Cosine similarity.
    """
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(w, 0.0) for w, x in sorted(a.items()))


# ------------------------------------------------------------------ evaluation helpers
