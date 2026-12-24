"""Generate definition candidates from explicit, independently locatable source spans."""

from collections import defaultdict
from functools import lru_cache
import re

from . import meanings
from .definition_spans_v10 import ARTICLE, CUE, Proposal, features
from .equation_structure_v8 import canonicalize
from .meaning_candidates import MARKER, Sentence, render
from .meaning_features_v3 import bare_generic, phrase_key
from .symbol_notation_v10 import operator
from .symbol_notation_v11 import exact_literal, identifier, normalized_tex

ANY = r"Zsym\d+"
PREDICATE = rf"(?:{CUE}|is\s+called|are\s+called)"
COPULA = r"(?:is|are|be|being|denotes?|represents?|means?|stands\s+for)"
LIST_JOIN = r"\s*(?:,\s*(?:and\s+)?|\band\s+)"
RESPECTIVELY = re.compile(
    rf"(?P<subjects>{ANY}(?:{LIST_JOIN}{ANY})+)\s+(?:are|denote|represent)\s+(?P<objects>.+?),?\s+respectively\b",
    re.I,
)
# Common parallel modifiers can share a noun in the final conjunct.
# Their spelling remains source text. We do not synthesize missing words.
SHARED_COMPARISONS = {
    ("real", "imaginary"), ("upper", "lower"), ("left", "right"),
    ("positive", "negative"), ("first", "second"), ("local", "global"),
    ("training", "test"), ("forward", "backward"),
}
SHARED_TAIL = re.compile(
    r"\b(?:in|of|to|on|for|from|with)\s+(?:the|an?|their|its)\s+(\w+)\s+and\s+(?:(?:the|an?|their|its)\s+)?(\w+)\s+\w+",
    re.I,
)
NEW_CLAUSE = re.compile(
    rf"\s*(?:[,;]\s*)?(?:and|but|while|where|whereas)\s+(?:{ANY}\s+{COPULA}\b|we\b|which\b|the\s+following\b)",
    re.I,
)
DISCOURSE = re.compile(r"\s+(?:respectively|as follows|in this (?:paper|section|work)|because|whereas|provided that)\b", re.I)
APPLICATION_NOUN = re.compile(
    r"\b(?:function|operator|mapping|map|kernel|distribution|likelihood|probability|policy|density|transform|"
    r"coefficient|expectation|norm|reward|cost|distance|loss|activation|similarity)\b", re.I,
)
DANGLING = re.compile(r"\b(?:and|or|the|of|for|in|to|with|by|that|which|a|an|such|defined)\s*$|\w-$", re.I)
RELATIVE = re.compile(r"\b(?:that|which|whose)\b", re.I)
NONDEF = re.compile(
    r"^(?:not|no|equal|greater|less|larger|smaller|higher|lower|given|chosen|defined|assumed|called|"
    r"used|satisfied|same|different|possible|approximately|about)\b", re.I,
)
DISALLOWED_FORMULA = re.compile(r"=|\\(?:implies|iff|sim|approx|cong|geq?|leq?)\b")


@lru_cache(maxsize=16384)
def subject(value):
    """Distinguish literal notation, a typed declaration and an application head."""
    if key := exact_literal(value):
        return key, "literal"
    parsed = canonicalize(normalized_tex(value))
    if parsed.error or parsed.unknown or len(parsed.rows) != 1:
        return None
    row = parsed.rows[0]
    if len(row) < 3 or not (head := identifier(row[0])) or head.key != head.written:
        return None
    sep = operator(row[1])
    if sep in {"∈", "⊆", "⊂", ":"}:
        if not any(operator(node) in {"=", ",", "≠", ";"} for node in row[2:]):
            return head.key, "typed"
        return None
    if sep != "(" or operator(row[-1]) != ")":
        return None
    depth = 0
    for i, node in enumerate(row[1:], 1):
        atom = operator(node)
        depth += int(atom == "(") - int(atom == ")")
        if depth <= 0 and i != len(row) - 1:
            return None
    return (head.key, "applied") if depth == 0 else None


def top_level(text, start):
    """Yield character offsets outside balanced parentheses and square brackets."""
    stack = []
    for i in range(start, len(text)):
        c = text[i]
        if not stack:
            yield i
        if c in "([":
            stack.append(")" if c == "(" else "]")
        elif stack and c == stack[-1]:
            stack.pop()


def span_end(text, start):
    """Stop at a peer clause while retaining nested and relative qualifiers."""
    for i in top_level(text, start):
        c = text[i]
        if c in "!?;":
            return i
        if c == "." and not (i > start and i + 1 < len(text) and text[i-1].isdigit() and text[i+1].isdigit()):
            return i
        if c == "," or NEW_CLAUSE.match(text, i) or DISCOURSE.match(text, i):
            return i
    return len(text)


def ordered_spans(text, start, end, size):
    """Split an explicit ordered list only when the mapping is unique."""
    offsets = set(top_level(text[:end], start))
    commas = [i for i in sorted(offsets) if text[i] == ","]
    separators = [m for m in re.finditer(r",\s*(?:and\s+)?|\s+and\s+", text[start:end], re.I)
                  if start + m.start() in offsets]
    if len(commas) == size - 1:
        separators = [m for m in separators if m[0].startswith(",")]
    if len(separators) != size - 1:
        return []
    starts = [start] + [start + m.end() for m in separators]
    ends = [start + m.start() for m in separators] + [end]
    return list(zip(starts, ends, strict=True))


def nominal(item, target, span, rule, priority, role):
    """Check that the candidate is a contiguous nominal phrase with valid anchors."""
    start, end = span
    text = item.doc.text
    start += len(text[start:end]) - len(text[start:end].lstrip())
    if article := ARTICLE.match(text[start:end]):
        start += article.end()
    end = start + len(text[start:end].rstrip(" \t,;:."))
    raw = text[start:end]
    if (not raw or not 1 <= len(raw.split()) <= 26 or NONDEF.match(raw) or DANGLING.search(raw)
            or raw.count("(") != raw.count(")") or raw.count("[") != raw.count("]")):
        return None
    tokens = [t for t in item.doc if start <= t.idx - item.doc.start_char < end]
    nouns = [t for t in tokens if t.pos_ in {"NOUN", "PROPN"} and not MARKER.fullmatch(t.text)]
    if not nouns or not tokens or tokens[0].pos_ in {"ADP", "SCONJ", "PRON", "AUX"}:
        return None
    if tokens[-1].pos_ == "ADJ" and re.search(r"\b(?:in|of|to|on|for)\s+(?:the|an?|their|its)\b", raw, re.I):
        # Coordinated ellipsis can put the shared noun outside this contiguous span.
        return None
    token_ids = {t.i for t in tokens}
    root = next((t for t in nouns if t.head.i not in token_ids or t.dep_ in {"attr", "dobj", "oprd"}), nouns[-1])
    relative = RELATIVE.search(raw)
    if any(t.pos_ in {"AUX", "VERB"} and t.tag_ not in {"VBG", "VBN"}
           and (not relative or t.idx - item.doc.start_char - start < relative.start()) for t in tokens):
        return None
    for match in MARKER.finditer(raw):
        j = int(match[1])
        if j >= len(item.inline) or DISALLOWED_FORMULA.search(item.inline[j]):
            return None
    value = render(raw, item.inline)
    if bare_generic(value) or (role == "applied" and not APPLICATION_NOUN.search(value)):
        return None
    return Proposal(value, rule, 7, priority, start, end, item, item, target, root.i)


def shared_nominal_coordination(text):
    """Recognize unsafe splitting of parallel modifiers with a final shared noun."""
    for ordered in RESPECTIVELY.finditer(text):
        for match in SHARED_TAIL.finditer(ordered["objects"]):
            pair = tuple(word.casefold() for word in match.groups())
            if pair in SHARED_COMPARISONS or pair[::-1] in SHARED_COMPARISONS:
                return True
    return False


def sentence_candidates(item, slots):
    """Bind each phrase to the actual subject, using source order for coordinated definitions."""
    text = item.doc.text
    ordered = list(RESPECTIVELY.finditer(text))
    ordered_subjects = set()
    for match in ordered:
        markers = list(MARKER.finditer(match["subjects"]))
        positions = [int(m[1]) for m in markers]
        ordered_subjects.update(positions)
        if shared_nominal_coordination(match[0]):
            continue
        spans = ordered_spans(text, *match.span("objects"), len(positions))
        if not spans or len(set(positions)) != len(positions):
            continue
        # A final plural common head can scope over earlier list fragments.
        # Those fragments have no complete contiguous definition on their own.
        last = text[slice(*spans[-1])].strip()
        head_is_plural = any(t.tag_ in {"NNS", "NNPS"} and
                             t.idx + len(t) - item.doc.start_char == spans[-1][1]
                             for t in item.doc)
        if head_is_plural and len(last.split()) > 1 and not re.match(r"^(?:a|an|the)\s+", last, re.I):
            spans = [span if re.match(r"^\s*(?:a|an|the)\s+", text[slice(*span)], re.I) else None
                     for span in spans[:-1]] + [spans[-1]]
        for j, span in zip(positions, spans, strict=True):
            if span is None:
                continue
            if j in slots:
                key, role, target = slots[j]
                if (found := nominal(item, target, span, "v11_ordered_list", 5, role)):
                    yield key, found

    for j, (key, role, target) in slots.items():
        if j in ordered_subjects:
            continue
        marker = rf"\bZsym{j}\b"
        for rule, pattern, priority in (
            ("v11_explicit_predicate", rf"{marker}\s+{PREDICATE}\s+", 5),
            ("v11_introduction", rf"\blet\s+{marker}\s+(?:be|denote|represent)\s+", 5),
            ("v11_copula", rf"{marker}\s+(?:is|are|being)\s+(?=(?:the|a|an|our)\b)", 4),
        ):
            for hit in re.finditer(pattern, text, re.I):
                end = span_end(text, hit.end())
                if (found := nominal(item, target, (hit.end(), end), rule, priority, role)):
                    yield key, found
        for rule, pattern, priority in (
            ("v11_reverse_denotation",
             rf"(?:\b(?:the|our|a|an)\s+|\b(?:denote|represent)\s+)([^,;.!?]{{3,185}}?),?\s+(?:(?:denoted|represented)\s+)?\b(?:by|as)\s+{marker}", 5),
            ("v11_apposition", rf"\b(?:the|a|an|our)\s+([^,;.!?()]+?)\s*\(\s*{marker}\s*\)", 4),
            ("v11_apposition", rf"{marker}\s*,\s*((?:the|a|an)\s+[^,;.!?]+?)\s*(?=[,;.]|$)", 4),
        ):
            for hit in re.finditer(pattern, text, re.I):
                if rule == "v11_reverse_denotation" and not re.search(r"\b(?:denot\w*|represent\w*)\b", hit[0], re.I):
                    continue
                if found := nominal(item, target, hit.span(1), rule, priority, role):
                    yield key, found


def source_candidates(nlp, book, keys, contexts):
    """Parse only paragraphs with a resolvable local identity from this track."""
    paragraphs = []
    for i, par in enumerate(book.corpus.paragraphs):
        if not par.inline or par.in_float or not par.use_for_meanings:
            continue
        inline = [entry.latex for entry in par.inline]
        subjects = {j: resolved for j, latex in enumerate(inline) if (resolved := subject(latex)) and resolved[0] in keys}
        if subjects:
            text = meanings.PH_RE.sub(lambda m: f"Zsym{m[1]}", par.text)
            paragraphs.append((i, par.id, inline, subjects, text))
    result = defaultdict(list)
    index = 0
    for doc, (i, paragraph, inline, subjects, _) in zip(
            nlp.pipe((p[-1] for p in paragraphs), batch_size=48, n_process=1), paragraphs, strict=True):
        for sent in doc.sents:
            index += 1
            targets = {}
            for token in sent:
                if (match := MARKER.fullmatch(token.text)) and (j := int(match[1])) in subjects:
                    key, role = subjects[j]
                    targets[j] = key, role, token.i
            if not targets:
                continue
            item = Sentence(sent, inline, paragraph, index, {}, i)
            for key, candidate in sentence_candidates(item, targets):
                data = features(candidate, contexts[key])
                marker = int(MARKER.fullmatch(sent.doc[candidate.target].text)[1])
                data["association"] = targets[marker][1]
                data["locator"]["source_mention_latex"] = inline[marker]
                result[key].append(data)
    return dict(result)


def source_publication(candidates, retained, minimum):
    """Use only anchored explicit phrases with evidence compatible at paper scope."""
    explicit = defaultdict(list)
    for candidate in candidates:
        if candidate["priority"] >= minimum and (candidate["priority"] >= 5 or candidate["association"] != "applied"):
            explicit[phrase_key(candidate["phrase"])].append(candidate)
    if not explicit:
        return retained
    leaders = [max(rows, key=lambda a: (a["priority"], a["vector"]["near_display"],
                                       -a["locator"]["sentence_index"])) for rows in explicit.values()]
    leaders.sort(key=lambda c: (-c["priority"], -len(explicit[phrase_key(c["phrase"])]), c["locator"]["sentence_index"]))
    winner = leaders[0]
    if len(leaders) > 1:
        # A leading phrase may extend a shorter description of the same head.
        strongest = [row for row in leaders if row["priority"] == winner["priority"]]
        for other in strongest[1:]:
            a, b = phrase_key(winner["phrase"]), phrase_key(other["phrase"])
            if winner["head"] != other["head"] or not (a.startswith(b + " ") or b.startswith(a + " ")):
                return None
            if len(b) > len(a):
                winner = other
    return {**winner, "source_support": [{
        "evidence": x["evidence"], "locator": x["locator"], "rule": x["rule"]}
        for x in explicit[phrase_key(winner["phrase"])]]}
