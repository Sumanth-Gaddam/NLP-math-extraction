"""Extract and validate explicit equation name constructions."""
from __future__ import annotations

import re
from pathlib import Path

from ._io import write_csv
from .equations import equation_order

PH_RE = re.compile("\u27e6(\\d+)\u27e7")
NAME_HEAD = (r"equation|equations|inequality|loss|objective|bound|law|rule|update|identity|formula|distance|"
             r"divergence|metric|estimator|condition|relation|constraint|dynamics|Hamiltonian|Lagrangian|"
             r"function|operator|transform|kernel|entropy|lower bound|expansion|recursion|algorithm|score|"
             r"criterion|approximation|model|regularizer|regulariser|matrix|distribution|likelihood|complexity|"
             r"conditions|norm|kernel|policy|algorithm|recursion|scheme|map|measure|potential|product|transformation")
NAME_RE = re.compile(rf"(?:\b(?:the|an?|our|its)\s+((?:[\w'’-]+\s+){{0,4}}?(?:{NAME_HEAD}))\b"
                     rf"|\b([A-Z][\w-]*['’]s\s+(?:{NAME_HEAD}))\b)")

GENERIC_NAME = re.compile(r"^(?:the|a|an|our|this|following|above|first|second|same|resulting|new|"
                          r"final|corresponding|general|standard|full|simple|following equation)\b", re.I)
WEAK_MODS = {"lower", "upper", "tight", "tighter", "following", "more", "new", "simple", "general", "final",
             "total", "above", "resulting", "overall", "less"}

GENERIC_HEADS = {"bound", "objective", "loss", "function", "equation", "model", "formula", "distribution",
                 "matrix", "norm", "rule", "update", "condition", "conditions", "inequality", "identity",
                 "relation", "expression", "metric", "score", "kernel", "operator", "policy", "map", "measure"}

TECH_SINGLE = re.compile(r"\bthe\s+(Lagrangian|Hamiltonian|Hessian|Jacobian|Laplacian|ELBO|Lindbladian)\b")

ABBR = re.compile(r"\b(Eqs|Eq|Figs|Fig|Refs|Ref|Secs|Sec|Thm|Lem|Prop|Def|Alg|App|Tab|cf|vs|resp|e\.g|i\.e|et al)\.")

ALGO_LEAD = re.compile(r"^\s*(?:Parameters|Input|Inputs|Initialize|Initialise|Require|Ensure|Output|Procedure)\s*:", re.I)

DET = r"(?:the\s+|a\s+|an\s+|our\s+|this\s+)?"

MODIFIER_NOUNS = (r"range|ranges|level|levels|part|parts|order|derivative|derivatives|sign|limit|bounds?|gradient|"
                  r"gradients|hessian|expectation|variance|minimum|maximum|minimizer|minimiser|maximizer|sum|product|"
                  r"combination|approximation|estimate|estimator|respect")


def find_name(lead: str) -> str | None:
    """Find an explicit equation name in a sentence.

    Parameters
    ----------
    lead : str
        Lead-in or reference sentence.

    Returns
    -------
    str or None
        First qualifying construction.
    """
    for m in NAME_RE.finditer(PH_RE.sub(" ", lead)):
        phrase = re.sub(r"\s+", " ", m.group(1) or m.group(2)).strip()
        if re.search(r"\band\b", phrase):
            continue
        phrase = re.split(r"\s+(?:as|through|using|via|by|with|from)\s+", phrase)[0]
        words = phrase.split()
        core = [w for w in words if w.lower() not in {"the", "a", "an", "our", "this", "following", "above"}]
        if not core or (len(core) < 2 and not m.group(2)):
            continue
        if not any(w[0].isupper() for w in core[:-1]) and core[-1].lower() not in {
                "loss", "objective", "update", "bound", "divergence", "entropy", "lower bound"}:
            continue
        name = " ".join(core)
        if GENERIC_NAME.match(name):
            continue
        return name
    return None


def plain(text: str) -> str:
    """Strip inline math and normalize whitespace.

    Parameters
    ----------
    text : str
        Rendered evidence text.

    Returns
    -------
    str
        Plain prose suitable for name matching.
    """
    return re.sub(r"\s+", " ", re.sub(r"\$[^$]*\$", " ", text or "")).strip()


def split_sents(text: str) -> list[str]:
    """Split rendered evidence while protecting common abbreviations.

    Parameters
    ----------
    text : str
        Rendered prose with optional inline math.

    Returns
    -------
    list of str
        Sentences in evidence order.
    """
    prot = ABBR.sub(lambda m: m.group(1) + "\u2024", text or "")
    return [s.replace("\u2024", ".") for s in re.split(r"(?<=[.?!])\s+(?=[A-Z$(])", prot.strip()) if s.strip()]


def name_rx(name: str) -> str:
    """Build a pattern that accepts both apostrophe forms and flexible whitespace.

    Parameters
    ----------
    name : str
        Candidate equation name.

    Returns
    -------
    str
        Regular expression matching the name.
    """
    out = []
    for part in re.split(r"(['’]|\s+)", name):
        if part in ("'", "’"):
            out.append("['’]")
        elif part.isspace():
            out.append(r"\s+")
        elif part:
            out.append(re.escape(part))
    return "".join(out)


def clean_name(name: str) -> str:
    """Trim weak initial modifiers and generic tails.

    Parameters
    ----------
    name : str
        Candidate name phrase.

    Returns
    -------
    str
        Name after the lexical trimming rules.
    """
    words = name.split()
    while len(words) > 2 and words[0].lower() in WEAK_MODS - {"lower", "upper", "tight", "total", "overall"}:
        words.pop(0)
    if len(words) == 2 and words[0].lower() in {"more", "less", "new", "following", "above"}:
        words.pop(0)
    out = " ".join(words)
    return re.split(r"\s+of\s+(?:any|a|an|the|each|every|all|this|these|its)\b", out)[0].strip()


def generic_name(name: str) -> bool:
    """Check for a generic equation name without a distinguishing modifier.

    Parameters
    ----------
    name : str
        Cleaned candidate name.

    Returns
    -------
    bool
        Whether the remaining head is generic.
    """
    core = [w for w in name.lower().split() if w not in WEAK_MODS]
    return len(core) <= 1 and (not core or core[0] in GENERIC_HEADS)


def name_rule_e4(name: str, lead: str) -> str | None:
    """Check for a symbol explanation or a descriptive apposition.

    Parameters
    ----------
    name : str
        Candidate equation name.
    lead : str
        Plain lead-in sentence.

    Returns
    -------
    str or None
        Rejection reason when the construction is an explanation or apposition.
    """
    if re.match(r"^\s*with\b", lead or "", re.I):
        return "lead-in starting with 'with' lists symbol explanations"
    n = name_rx(name)
    if re.search(rf",\s*{DET}{n}\s+of\b[^,]{{0,60}},", lead or "", re.I):
        return "name is an apposition describing another quantity (', the X of Y,')"
    return None


def n3_decide(name: str, lead: str, labels: list[str], repeated: bool) -> tuple[bool, str]:
    """Rule N3: keep a name candidate unless an explicit rejection rule applies.

    Parameters
    ----------
    name : str
        Candidate name (already cleaned).
    lead : str
        Lead-in sentence without maths.
    labels : list of str
        Author numbers of the equation.
    repeated : bool
        True if an earlier display of the same paper used the same lead-in.

    Returns
    -------
    tuple
        (keep, reason).
    """
    reason = name_rule_e4(name, lead)
    if reason:
        return False, reason
    n = name_rx(name)
    if ALGO_LEAD.match(lead):
        return False, "lead-in is an algorithm box"
    m = re.search(n, lead, re.I)
    if not m:
        return False, "name not in the lead-in sentence"
    if generic_name(name):
        return False, "generic head without a distinguishing modifier"
    if repeated:
        return False, "same lead-in as an earlier display; name kept for the first display only"
    if re.search(rf"\b(?:using|applying|apply|from|via|with|by\s+applying|starting\s+from|plugging\s+in)\s+{DET}"
                 rf"(?:[\w'’-]+\s+){{0,3}}?{n}\b.*\b(?:we|one)\s+(?:obtain|obtains|get|gets|have|has|find|arrive|"
                 rf"see|derive|conclude)\b", lead, re.I):
        return False, "name is a tool used to derive the display ('using X we obtain')"
    if re.search(rf"{n}\s*,?\s+(?:yields|gives|leads\s+to|results\s+in|produces)\s+(?:the|a|an)\s+", lead, re.I):
        return False, "name produces another quantity that the display shows ('X yields the Y')"
    if re.search(rf"\b(?:substituting|plugging|inserting|starting\s+from|applying)\s+{DET}(?:above\s+)?"
                 rf"(?:[\w'’-]+\s+){{0,2}}?{n}", lead, re.I):
        return False, "name is substituted into the display"
    ref = re.search(rf"{n}\s*(?:\(\s*(?:Eqs?\.?|Equation)?\s*([\d.]+)\s*\)|\s+(?:in\s+|of\s+)?(?:Eqs?\.?|Equation)\s*\(?\s*([\d.]+))",
                    lead, re.I)
    if ref:
        num = (ref.group(1) or ref.group(2) or "").rstrip(".")
        if num not in labels and not re.search(r"rewritten|reformulated|restated|can be written|becomes", lead, re.I):
            return False, f"name refers to another equation ({num})"
    if re.search(rf"\b(?:{MODIFIER_NOUNS})\s+(?:of|to)\s+{DET}{n}", lead, re.I):
        return False, "name is the modifier of another noun ('the gradient of the X')"
    if re.search(rf"\b(?:sum|combination|product|mixture|difference|ratio|composition)\s+of\b[^.]*\band\s+{DET}{n}",
                 lead, re.I):
        return False, "name is one operand of a combination ('sum of the A and the X')"
    if re.search(rf"\b(?:related|proportional|equal|compared|relative|close|similar|identical)\s+to\s+{DET}{n}",
                 lead, re.I):
        return False, "name is a comparison object ('related to the X')"
    tail = lead[m.end():]
    decomposes = re.search(r"\b(?:decompos\w*|split\w*|separat\w*|express\w*|rewrit\w*)\b", lead[:m.start()], re.I)
    if not decomposes and re.search(r"\band\s+(?:the|a|an)\s+[\w\s'’,-]{3,80}?\s*,?\s*(?:as|by|is|are|given\s+by|defined\s+(?:as|by))"
                 r"\s*[:,]?\s*$", tail, re.I):
        return False, "a later noun phrase introduces the display"
    return True, "name in the lead-in introducing the display"


def name_candidates(lead: str) -> list[str]:
    """Find name constructions and order them by their position.

    Parameters
    ----------
    lead : str
        Lead-in to the equation.

    Returns
    -------
    list of str
        Distinct name candidates in sentence order.
    """
    text = re.sub(r"\s+", " ", re.sub(r"\([^()]*\)", " ", plain(lead)))
    starts = sorted({m.start() for m in re.finditer(r"\b(?:the|an?|our|its)\s", text, re.I)} |
                    {m.start() for m in re.finditer(r"\b[A-Z][\w-]*['’]s\s", text)})
    cands = []
    for pos in starts:
        found = find_name(text[pos:])
        if found:
            found = clean_name(found)
            if found and found not in cands:
                cands.append(found)
    for m in TECH_SINGLE.finditer(text):
        if m.group(1) not in cands:
            cands.append(m.group(1))

    def where(c):
        """Locate the last occurrence of a candidate name.

        Parameters
        ----------
        c : str
            Candidate to locate.

        Returns
        -------
        int
            Last start offset, or -1 if absent.
        """
        hits = [h.start() for h in re.finditer(name_rx(c), text, re.I)]
        return hits[-1] if hits else -1
    return sorted(cands, key=where)


def apply_names(ds: dict, pv: dict, out_dir: Path) -> None:
    """Update equation names and record the candidates considered for review.

    Parameters
    ----------
    ds : dict
        Dataset whose equation records and audit trails are updated in place.
    pv : dict
        Provenance with the author's labels for each equation.
    out_dir : Path
        Directory for the name review CSV.
    """
    order = sorted(ds["equations"], key=equation_order)
    seen_lead, rows = set(), []
    for eid in order:
        rec = ds["equations"][eid]
        trail = rec["audit-trail"]
        n_lead = int((re.search(r"lead-in (\d) sent", trail.get("extract_info", "")) or [0, 0])[1])
        info = rec.get("info") or ""
        seg0 = info.split(" … ")[0] if n_lead else ""
        lead = plain(split_sents(seg0)[-1]) if seg0 else ""
        labels = [str(x) for x in (pv["equations"].get(eid, {}).get("equation_labels") or [])]
        key = (eid.rsplit("-", 1)[0], lead)
        repeated = bool(lead) and key in seen_lead
        if lead:
            seen_lead.add(key)
        old = rec.get("name")
        final, reason, tried = None, "no name construction", []
        for cand in reversed(name_candidates(lead) if lead else []):
            keep, why = n3_decide(cand, lead, labels, repeated)
            tried.append(f"{cand}: {why}")
            if keep:
                final, reason = cand, why
                break
        if final is None and not tried and old:
            hit = any(re.search(rf"{name_rx(old)}\s*\(\s*(?:Eq\.?\s*)?{re.escape(lab)}\s*\)", plain(info), re.I)
                      for lab in labels)
            if hit:
                final, reason = old, "named in a sentence citing this equation's own number"
            tried.append(f"{old}: {'kept' if hit else 'name only from a sentence about another display'}")
        if final is None and tried:
            reason = tried[-1]
        rec["name"] = final
        trail["extract_name"] = (f"N3 keep '{final}': {reason}" if final else
                                 (f"N3 reject: {'; '.join(tried)[:240]}" if tried else "no explicit name construction"))
        if tried:
            rows.append([eid, old or "", final or "", "keep" if final else "reject", " | ".join(tried)[:400],
                         lead[:300], "", ""])

    write_csv(out_dir / "NAMES_AUDIT_V5.csv",
              ["equation_id", "name_9e", "name_n3", "decision", "candidates_tried",
               "lead_in_sentence", "label", "notes"], rows)
