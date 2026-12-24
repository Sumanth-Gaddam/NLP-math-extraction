"""Generate bounded, source-locatable definition phrases for exact identifiers."""

from collections import defaultdict
from dataclasses import dataclass
import re

from . import meanings
from .equation_structure_v8 import canonicalize
from .meaning_candidates import MARKER, Sentence, render
from .meaning_features_v3 import bare_generic, contradictory, phrase_key, strict_match
from .symbol_notation_v10 import distinct, exact_literal, from_mathml, from_tex, identifier, operator

CUE = r"(?:denotes?|represents?|means?|stands?\s+for|refers?\s+to|is\s+defined\s+as)"
ARTICLE = re.compile(r"^(?:(?:the|a|an|our|its|this|these|their|each|some)\s+)+", re.I)
BREAK = re.compile(r"[,;.!?]|\b(?:where|whereas|when|while|unless|because|respectively|and\s+(?:we|Zsym\d+))\b", re.I)
NEXT = re.compile(r"^(?:it|this\s+(?:symbol|notation|quantity|variable))\s+" + CUE + r"\s+", re.I)
TAIL_PROPERTY = re.compile(r"\b(?:is|are|was|were|has|have|satisfies|equals|depends|can|will|must)\b", re.I)
COMPARATIVE = re.compile(r"^(?:equal|greater|less|higher|lower|larger|smaller|large|small|positive|negative|"
                         r"bounded|nonnegative|nonpositive|constant|independent|orthogonal|proportional)\s*(?:$|than\b|to\b|by\b|of\b)", re.I)
PREPS = {"of", "for", "in", "on", "between", "across", "over", "at", "from", "with", "under", "per"}
PARTICIPLE = {"compose", "consist", "contain", "form", "obtain", "compute", "train", "learn", "associate", "use"}
COORDINATED = re.compile(
    r"^.*?((?:Zsym\d+\s*(?:,\s*(?:and\s+)?|and\s+))+Zsym\d+)\s+"
    r"(?:denote|represent|are)\s+(.+?),?\s+respectively\b", re.I)


@dataclass(frozen=True)
class Proposal:
    """Eligible phrase with the identity mention and the source-span locator."""

    phrase: str
    rule: str
    stage: int
    priority: int
    start: int
    end: int
    item: Sentence
    anchor: Sentence
    target: int
    head: int


def index_paper(nlp, corpus, paper_keys, track):
    """Parse relevant paragraphs once and preserve neighbors for cross-sentence rules."""
    texts, metadata = [], []
    for i, par in enumerate(corpus.paragraphs):
        if not (par.inline and par.use_for_meanings and not par.in_float):
            continue
        inline, keys, single = [], [], []
        for formula in par.inline:
            inline.append(formula.latex)
            values = (from_mathml((formula.mathml,)) if track == "html" and formula.mathml
                      else from_tex(formula.latex)[0])
            literal = exact_literal(formula.latex)
            keys.append(set(distinct(values)) | ({literal} if literal else set()))
            single.append(literal)
        if not any(w & paper_keys for w in keys):
            continue
        texts.append(meanings.PH_RE.sub(lambda m: f"Zsym{m[1]}", par.text))
        metadata.append((i, par.id, inline, keys, single))
    exact, loose, all_sentences = defaultdict(list), defaultdict(list), {}
    order = 0
    for doc, (i, paragraph, inline, keys, single) in zip(nlp.pipe(texts, batch_size=48, n_process=1), metadata, strict=True):
        for span in doc.sents:
            order += 1
            targets = defaultdict(list)
            for token in span:
                marker = MARKER.fullmatch(token.text)
                if marker and int(marker[1]) < len(keys):
                    j = int(marker[1])
                    for key in sorted(keys[j] & paper_keys):
                        targets[key].append((token.i, j, single[j] == key))
            result = Sentence(span, inline, paragraph, order, targets, i)
            all_sentences[order] = result
            for key, items in targets.items():
                (exact if any(value[2] for value in items) else loose)[key].append(result)
    return (exact, loose), all_sentences


def bounded_end(text, start):
    """Find the first independent clause boundary after a definition trigger."""
    return min(len(text), start + 210, (hit.start() if (hit := BREAK.search(text, start)) else len(text)))


def proposal(item, anchor, target, start, end, rule, stage, priority):
    """Confirm a nominal, contiguous source phrase and reject unrelated formulae."""
    span = item.doc
    raw = span.text[start:end]
    front = re.match(r"\s+", raw)
    start += front.end() if front else 0
    advanced = ARTICLE.match(span.text[start:end])
    start += advanced.end() if advanced else 0
    while end > start and span.text[end - 1] in " \t,;:.":
        end -= 1
    text = span.text[start:end]
    if not text or len(text.split()) > 25 or COMPARATIVE.match(text):
        return None
    if text.casefold().startswith(("not ", "no ", "some ", "such ", "given ", "defined ", "chosen ")):
        return None
    tokens = [t for t in span if start <= t.idx - span.start_char < end]
    nouns = [t for t in tokens if t.pos_ in ("NOUN", "PROPN") and not MARKER.fullmatch(t.text)]
    if not nouns or any(t.pos_ in {"VERB", "AUX"} and t.tag_ not in {"VBG", "VBN"} for t in tokens):
        return None
    if TAIL_PROPERTY.search(text):
        return None
    hit = nouns[0]
    if tokens and tokens[0].pos_ in {"VERB", "AUX", "PRON", "ADP", "SCONJ"} and tokens[0].tag_ not in {"VBG", "VBN"}:
        return None
    for marker in MARKER.finditer(text):
        i = int(marker[1])
        if i >= len(item.inline) or re.search(r"=|\\(?:in|sim|approx|to)\b", item.inline[i]):
            return None
    val = render(text, item.inline)
    if bare_generic(val) or val.endswith((" and", " or", " of", " with", " for", " in", " to", " by")):
        return None
    return Proposal(val, rule, stage, priority, start, end, item, anchor, target, hit.i)


def direct(item, token, marker):
    """Find explicit copulas, denotations, parentheticals, and forward introductions."""
    text = item.doc.text
    patterns = (
        ("denotation", rf"\b{marker}\b\s+{CUE}\s+", 4),
        ("let", rf"\blet\s+{marker}\b\s+(?:be|denote|represent)\s+", 4),
        ("copula", rf"\b{marker}\b\s+(?:is|are|was|were)\s+(?=(?:the|a|an|our|its|some)\b)", 3),
        ("where_list", rf"(?:\bwhere\s+|[,;]\s*){marker}\b\s*[:–—]\s+", 3),
    )
    for rule, pattern, priority in patterns:
        for hit in re.finditer(pattern, text, re.I):
            if found := proposal(item, item, token, hit.end(), bounded_end(text, hit.end()), rule, 1, priority):
                yield found
    for rule, pattern, priority in (
            ("reverse_denotation", rf"(?:\b(?:the|a|an|our)\s+)([^,;:.!?]{{2,145}}?),?\s+(?:denoted|represented)\s+by\s+{marker}\b", 4),
            ("forward_denotation", rf"\b(?:denote|represent)\s+([^,;:.!?]{{2,145}}?)\s+by\s+{marker}\b", 4),
            ("by_symbol", rf"\b(?:denote|represent)\s+by\s+{marker}\b\s+([^,;:.!?]{{2,145}})", 4),
            ("parenthetical", rf"\b{marker}\b\s*\(([^()]{{3,120}})\)", 3),
            ("apposition", rf"\b{marker}\b\s*,\s*((?:the|a|an|our)\s+[^,;:.!?]{{2,145}})(?:[,;.]|$)", 3),
            ("reverse_parenthetical", rf"\b(?:the|a|an|our)\s+([^,;:.!?()]{{2,120}}?)\s*\(\s*{marker}\s*\)", 3)):
        for match in re.finditer(pattern, text, re.I):
            if found := proposal(item, item, token, *match.span(1), rule, 1, priority):
                yield found


def dependency(item, target):
    """Bind the complete noun phrase to the same governing definitional verb."""
    sent = item.doc
    token = sent.doc[target]
    verb = token.head
    if token.dep_ not in {"nsubj", "nsubjpass"} or verb.lemma_ not in {"be", "denote", "represent", "mean"}:
        return
    for head in verb.children:
        if head.dep_ not in {"attr", "dobj", "oprd"} or head.pos_ not in {"NOUN", "PROPN"}:
            continue
        if verb.lemma_ == "be" and not any(child.dep_ in {"det", "poss"} for child in head.children):
            continue
        included = {head.i}
        for child in head.children:
            if child.dep_ in {"det", "amod", "compound", "poss", "nummod", "quantmod"}:
                included.update(t.i for t in child.subtree)
            if ((child.dep_ == "prep" and child.lower_ in PREPS) or
                    (child.dep_ == "acl" and child.lemma_ in PARTICIPLE)):
                included.update(t.i for t in child.subtree if t.pos_ != "PUNCT")
        start, end = min(included), max(included)
        if not (sent.start <= start <= head.i <= end < sent.end):
            continue
        a, b = sent.doc[start], sent.doc[end]
        if found := proposal(item, item, target, a.idx - sent.start_char,
                             b.idx + len(b) - sent.start_char, "dependency_span", 2, 4):
            yield found


def coordinated(item, target):
    """Zip source-ordered symbols and phrases only under an explicit respectively cue."""
    text = item.doc.text
    match = COORDINATED.search(text)
    if not match:
        return
    markers = list(MARKER.finditer(match[1]))
    want = item.doc.doc[target].text
    pieces = list(re.finditer(r"[^,]+?(?=\s+(?:and\s+)|,|$)", match[2]))
    phrases = []
    for part in pieces:
        trimmed = re.match(r"\s*(?:and\s+)?", part[0], re.I).end()
        phrases.append((match.start(2) + part.start() + trimmed, match.start(2) + part.end()))
    phrases = [pair for pair in phrases if pair[0] < pair[1]]
    if len(phrases) != len(markers) or len({m[0] for m in markers}) != len(markers):
        return
    for marker, span in zip(markers, phrases, strict=True):
        if marker[0] == want:
            if found := proposal(item, item, target, *span, "respectively", 2, 4):
                yield found


def adjacent(item, target, neighbors):
    """Link an explicit anaphor to a unique prior exact mention in the same paragraph."""
    nxt = neighbors.get(item.index + 1)
    if not nxt or nxt.paragraph_index != item.paragraph_index or len(item.targets) != 1:
        return
    if len(list(MARKER.finditer(item.doc.text))) != 1 or MARKER.search(nxt.doc.text):
        return
    if not re.search(r"\b(?:introduce|define|consider|use|let|notation|symbol)\b", item.doc.text, re.I):
        return
    match = NEXT.match(nxt.doc.text)
    if match:
        if found := proposal(nxt, item, target, match.end(), bounded_end(nxt.doc.text, match.end()),
                             "adjacent_anaphor", 3, 3):
            yield found


def notation_head(value):
    """Recognize the syntactically marked head of a typed symbol or applied function."""
    parsed = canonicalize(value)
    if parsed.error or parsed.unknown or len(parsed.rows) != 1:
        return None
    row = parsed.rows[0]
    if len(row) <= 2 or not (head := identifier(row[0])) or head.key != head.written:
        return None
    if operator(row[1]) == "∈" and not any(operator(n) in {"=", ",", "<", ">", "⇒"} for n in row[2:]):
        return head.key, "typed_symbol"
    if operator(row[1]) != "(" or operator(row[-1]) != ")":
        return None
    balance = 0
    for i, node in enumerate(row[1:], 1):
        symbol = operator(node)
        balance += int(symbol == "(") - int(symbol == ")")
        if balance == 0 and i != len(row) - 1:
            return None
    return (head.key, "applied_function") if balance == 0 else None


def features(proposal, equation_context):
    """Extract evidence-only features and exact source offsets for a nominal span."""
    p = proposal
    text = p.item.doc.text
    evidence = render(text, p.item.inline)
    anchor = render(p.anchor.doc.text, p.anchor.inline)
    distance = abs(p.target - p.head)
    context = p.item.paragraph_index in equation_context
    locator = {"paragraph_id": p.item.paragraph, "paragraph_index": p.item.paragraph_index,
               "sentence_index": p.item.index, "paragraph_sentence_start": p.item.doc.start_char,
               "span_in_formula_placeholder_sentence": [p.start, p.end], "placeholder_sentence": text,
               "source_inline_latex": {str(m[1]): p.item.inline[int(m[1])] for m in MARKER.finditer(text)
                                       if int(m[1]) < len(p.item.inline)},
               "mention_paragraph_id": p.anchor.paragraph, "mention_sentence_index": p.anchor.index,
               "mention_token": p.target - p.anchor.doc.start}
    return {"phrase": p.phrase, "rule": p.rule, "stage": p.stage, "priority": p.priority,
            "evidence": evidence, "anchor_evidence": anchor, "locator": locator,
            "head": p.item.doc.doc[p.head].lemma_.casefold(),
            "vector": {"explicit_strength": p.priority, "exact": 1, "distance": min(distance, 50),
                       "phrase_words": len(p.phrase.split()), "source_position": min(p.item.index, 500),
                       "near_display": int(context), "cross_sentence": int(p.item is not p.anchor),
                       "from_dependency": int(p.rule == "dependency_span"), "rule": p.rule}}


def additions(index, neighbors, key, equation_context):
    """Run each candidate family against source-exact mentions only."""
    findings = []
    for item in index[0].get(key, ())[:45]:
        for token, marker, exact in item.targets[key]:
            if exact:
                name = f"Zsym{marker}"
                if COORDINATED.search(item.doc.text):
                    findings.extend(coordinated(item, token))
                    continue
                findings.extend(direct(item, token, name))
                findings.extend(dependency(item, token))
                findings.extend(adjacent(item, token, neighbors))
    result = [features(value, equation_context) for value in findings]
    for item in index[1].get(key, ())[:30]:
        for token, marker, exact in item.targets[key]:
            head = notation_head(item.inline[marker])
            if exact or not head or head[0] != key or COORDINATED.search(item.doc.text):
                continue
            for candidate in direct(item, token, f"Zsym{marker}"):
                parsed = features(candidate, equation_context)
                feature = head[1] + "_" + parsed["rule"]
                parsed.update(rule=feature, stage=6, priority=2)
                parsed["vector"].update(exact=0, explicit_strength=2, rule=feature)
                result.append(parsed)
    for item in index[0].get(key, ())[:45]:
        for token, marker, exact in item.targets[key]:
            if not exact:
                continue
            hit = re.search(rf"\bZsym{marker}\b\s+indicates?\s+", item.doc.text, re.I)
            if hit and (found := proposal(item, item, token, hit.end(), bounded_end(item.doc.text, hit.end()),
                                         "descriptive_indicates", 6, 2)):
                result.append(features(found, equation_context))
    return result


def conflicts(first, second):
    """Require a substantial independent disagreement before suppressing a publication."""
    return contradictory(first["phrase"], second["phrase"]) or (
        first["head"] != second["head"] and strict_match(first["phrase"], second["phrase"]) == 0
    )


def pool_for_stage(options, stage):
    """Collapse repeat evidence for a stage without letting later features leak backward."""
    matches = defaultdict(list)
    for row in options:
        if row["stage"] <= stage:
            matches[phrase_key(row["phrase"])].append(row)
    results = []
    for rows in matches.values():
        strong = sorted(rows, key=lambda x: (-x["priority"], x["stage"], x["vector"]["distance"],
                                             x["locator"]["sentence_index"], x["phrase"]))
        winner = strong[0]
        evidence = list({(r["evidence"], r["anchor_evidence"]): r for r in reversed(strong)
                         if r["priority"] >= 3}.values())
        results.append({**winner, "source_support": [{"evidence": r["evidence"], "anchor_evidence": r["anchor_evidence"],
                        "locator": r["locator"], "rule": r["rule"]} for r in evidence],
                        "generator_rules": sorted({r["rule"] for r in rows}),
                        "earned_support": len(evidence)})
    explicit = [row for row in results if row["priority"] >= 3]
    for row in results:
        incompatible = [op["phrase"] for op in explicit if op is not row and conflicts(row, op)]
        row["conflicts"] = incompatible if row["priority"] >= 3 else []
        row["features"] = {**row["vector"], "support": row["earned_support"],
                           "conflict_count": len(row["conflicts"])}
    return results
