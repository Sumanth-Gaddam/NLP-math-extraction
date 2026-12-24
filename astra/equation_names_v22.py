"""Conservative whole-formula names licensed by source syntax and native ownership."""
import re

from .equation_context_v22 import well_formed

HEADS = frozenset("equation equations inequality identity law formula bound relation condition "
                  "loss objective potential Hamiltonian Lagrangian Hessian Jacobian kernel entropy "
                  "distribution function gradient tensor ratio matrix operator update distance "
                  "regularizer measure estimator divergence norm likelihood coefficient recursion "
                  "constraint score metric".lower().split())
SINGLE = frozenset({"Hamiltonian", "Lagrangian", "Hessian", "Jacobian", "ELBO", "Laplacian"})
BAD = re.compile(r"\b(?:using|applying|via|satisfies|satisfy|arrives|does|we|they|"
                 r"is|are|has|have|was|were|will|can|which|that|following|corresponding|"
                 r"follows|implies|derive|derived|obtain|obtained|from|using|by)\b", re.I)
GENERIC = frozenset("new general simple previous same lower upper resulting total".split())
METHOD = re.compile(r"\b(?:using|applying|use|apply|by means of|based on|according to)\b", re.I)
NOUN = r"(?P<name>[^$\n:;.!?]+?)"
DET = r"(?:the|an?|our|its)\s+"
PATTERNS = [
    ("explicit_label", rf"^(?:this|the following) (?:equation|relation|identity|inequality|formula) "
     rf"is (?:called|named|known as)\s+(?:{DET})?{NOUN}\s*[.:]?$"),
    ("direct_definition", rf"(?:^|,\s*|\band\s+){DET}{NOUN}(?:\s+\$[^$]+\$)?\s+"
     rf"(?:is|can be)\s+(?:defined|written|given|expressed)\s+(?:by|as|via)"
     rf"(?:\s+(?:the\s+)?(?:following\s+)?(?:equation|expression|formula))?\s*[:,.]?$"),
    ("author_definition", rf"\b(?:we define|we introduce|we express|define|introduce|express)\s+"
     rf"{DET}{NOUN}(?:\s+as)?\s*[:,.]?$"),
    ("formula_representation", rf"\b{DET}{NOUN}\s+(?:in the form of|is given by|is defined by)\s+"
     rf"(?:Eq(?:uation)?\.?\s*)?\(?$"),
]


def valid_name(value):
    """Accept complete nominal phrases without converting them into shorter names."""
    words = re.findall(r"[^\W\d_][\w’'‐–-]*", value or "")
    if not words or BAD.search(value or "") or not well_formed(value):
        return False
    if re.search(r"[=$<>]", value) or len(words) > 30:
        return False
    if value in SINGLE:
        return True
    return (len(words) > 1 and words[-1].lower() in HEADS
            and not set(w.lower() for w in words[:-1]) <= GENERIC
            and words[0].lower() not in {"the", "a", "an", "from", "to", "of", "for", "with"})


def candidates(item):
    """Return exact noun-phrase spans supported by an owned source construction."""
    if not item["owned"] or item.get("shared") or not well_formed(item["text"]):
        return []
    text = item["text"]
    patterns = []
    if item["role"] == "lead" and item.get("distance", 0) == 0 and not item["links"]:
        patterns = PATTERNS[:3]
    elif item["role"] == "reference" and len(item["links"]) == 1:
        link = item["links"][0]
        text = text[:link["start"]].rstrip()
        reference_noun = r"(?P<name>[^$\n:;.!?]+?\b(?:equations?|inequality|identity|law|formula|relation|condition|Hamiltonian|Lagrangian))"
        patterns = [PATTERNS[3], ("native_reference_label",
                     rf"(?:^|\b){DET}{reference_noun}\s*(?:Eq(?:uation)?\.?\s*)?\(?$")]
    result = []
    for rule, pattern in patterns:
        for match in re.finditer(pattern, text, re.I):
            name = match["name"].strip()
            # A method used to derive the display does not name that display.
            if METHOD.search(text[:match.start("name")]) or not valid_name(name):
                continue
            if rule == "native_reference_label" and name.lower().split()[-1] not in {
                    "equation", "equations", "inequality", "identity", "law", "formula",
                    "relation", "condition", "hamiltonian", "lagrangian"}:
                continue
            a = match.start("name") + len(match["name"]) - len(match["name"].lstrip())
            b = a + len(name)
            result.append(dict(name=name, rule=rule, paragraph=item["paragraph"],
                               start=item["start"] + a, end=item["start"] + b,
                               ownership=item["ownership"]))
    return result


def choose(old, items):
    """Retain an old name only with positive exact support; reject conflicts."""
    proposals = [p for item in items for p in candidates(item)]
    proposals.sort(key=lambda p: (p["paragraph"], p["start"], p["end"], p["rule"]))
    distinct = {p["name"].casefold() for p in proposals}
    if len(distinct) != 1:
        return None, proposals, "conflicting_names" if distinct else "no_supported_name"
    supported = proposals[0]["name"]
    if old and any(p["name"] == old for p in proposals):
        return old, proposals, "retained_source_supported"
    return supported, proposals, "source_supported_name"
