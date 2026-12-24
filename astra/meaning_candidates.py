"""Generate source-grounded symbol definition candidates and ranker features."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import re

from . import meanings, symbols
from .latex_symbols import collect
from .schema import math_node

MARKER = re.compile(r"\bZsym(\d+)\b")
CUES = set("denote define represent call let refer stand mean name describe indicate write set".split())
DETS = set("the a an this that these those our its their each every some any same such all both another one".split())
TAIL = set("and or of for in to with that which where such if when at on".split())
GENERIC = set("function one case way result value term following form equation number thing such that which it we they there this".split())
DROPPED = {"relcl", "acl", "advcl", "conj", "cc", "punct", "appos", "parataxis"}
SUBJECT = {"nsubj", "nsubjpass"}
VERB_OBJS = {"attr", "dobj", "acomp", "oprd"}
LINKING = {"denote", "call", "write", "define", "name", "represent", "mean", "refer"}
RELATIONS = ("copula", "denote_obj", "appos_head", "compound_head", "t_in_r_subtree",
             "r_in_t_subtree", "prep_by", "same_np", "other")
RX = (
    ("re_is", r"{z}\s+(?:is|are)\s+(?:the|a|an)\s+([^,.;]{{3,60}})", .60),
    ("re_denotes", r"{z}\s+(?:denotes?|represents?|stands? for|refers? to|means?)\s+(?:(?:the|a|an)\s+)?([^,.;]{{3,60}})", .75),
    ("re_let", r"\blet\s+{z}\s+(?:be|denote)\s+(?:(?:the|a|an)\s+)?([^,.;]{{3,60}})", .75),
    ("re_prefix", r"\b(?:the|a|an)\s+([a-z][a-z \-]{{2,40}}?)\s+{z}(?!\s*(?:is\b|are\b|=|\\in))", .50),
    ("re_colon", r"{z}\s*[:–—-]\s+(?:(?:the|a|an)\s+)?([a-z][^,.;]{{3,60}})", .70),
    ("re_denoted_by", r"\b([a-z][a-z \-]{{3,50}}),?\s*(?:denoted|written)\s+(?:by\s+|as\s+)?{z}", .80),
)


@dataclass
class Sentence:
    """One parsed sentence with local formula annotations and mention targets."""

    doc: object
    inline: list[str]
    paragraph: str | None
    index: int
    targets: dict
    paragraph_index: int | None = None


def render(value, inline, marked=()):
    """Restore math annotations and optionally mark formulas for the target."""
    def insert(match):
        """Render a token as source formula or its marked contextual version."""
        i = int(match[1])
        if i >= len(inline):
            return match[0]
        return f"<sym> {inline[i]} </sym>" if i in marked else "$" + inline[i] + "$"
    return MARKER.sub(insert, value)


def mentions(formula, track, identity=meanings.canon):
    """Return canonical identifiers of a formula using the source's symbol parser."""
    if track == "html":
        mathml = math_node(formula.mathml) if formula.mathml else None
        values = symbols.extract([mathml], formula.latex)[0] if mathml is not None else []
    else:
        values = collect(formula.latex)
    return sorted({identity(sym) for sym in values})


def sentence_index(nlp, corpus, paper_keys, track, *, identity=meanings.canon, direct=False):
    """Index exact and loose mentions in source sentences, excluding figures and references."""
    paragraphs = [(i, p) for i, p in enumerate(corpus.paragraphs) if p.inline and p.use_for_meanings and not p.in_float
                  and len(p.text) >= 20]
    texts = []
    features = []
    for paragraph_index, par in paragraphs:
        inline = [item.latex for item in par.inline]
        keys = [mentions(item, track, identity) for item in par.inline]
        single = [values[0] if len(values) == 1 and identity(item) == values[0] else None
                  for item, values in zip(inline, keys)]
        if direct:
            for i, item in enumerate(inline):
                literal = identity(item)
                if literal in paper_keys:
                    keys[i] = [literal]
                    single[i] = literal
        if not any(value in paper_keys for values in keys for value in values):
            continue
        texts.append(meanings.PH_RE.sub(lambda m: f"Zsym{m[1]}", par.text))
        features.append((par.id, paragraph_index, inline, keys, single))
    exact, loose = defaultdict(list), defaultdict(list)
    index = 0
    for doc, (paragraph, paragraph_index, inline, keys, single) in zip(nlp.pipe(texts, batch_size=48, n_process=1), features):
        for sent in doc.sents:
            index += 1
            targets = defaultdict(list)
            for token in sent:
                marker = MARKER.fullmatch(token.text)
                if marker is None:
                    continue
                i = int(marker[1])
                if i < len(keys):
                    for key in keys[i]:
                        if key in paper_keys:
                            targets[key].append((token.i, i, single[i] == key))
            if not targets:
                continue
            record = Sentence(sent, inline, paragraph, index, targets, paragraph_index)
            for key, items in sorted(targets.items()):
                (exact if any(item[2] for item in items) else loose)[key].append(record)
    return exact, loose


def phrase_text(raw):
    """Trim determiners and trailing connective text from a source phrase."""
    words = raw.strip(" \t.,:;()–—").split()
    while words and (words[0].lower() in DETS or not re.search(r"[A-Za-z0-9]", words[0])):
        words.pop(0)
    while words and (words[-1].strip(".,:;").lower() in TAIL or MARKER.fullmatch(words[-1])):
        words.pop()
    val = " ".join(words).strip(" \t.,:;()–—")
    return val if 3 <= len(val) and len(words) <= 9 and val.lower() not in GENERIC else ""


def phrase_from_root(root, sent):
    """Build a bounded noun phrase from the root and its surviving dependents."""
    keep = []
    def visit(token):
        """Apply subtree cuts before collecting any descendant tokens."""
        if token.i < sent.start or token.i >= sent.end:
            return
        if token != root and (token.dep_ in DROPPED or token.dep_ == "prep" and token.lemma_ not in ("of", "for")):
            return
        keep.append(token)
        for child in token.children:
            visit(child)
    visit(root)
    return phrase_text(" ".join(t.text for t in sorted(keep, key=lambda x: x.i)))


def dependency_phrase(target, root):
    """Identify explicitly licit dependency-based definition relations."""
    if target.dep_ in SUBJECT and target.head == root.head and root.dep_ in VERB_OBJS:
        if target.head.lemma_ == "be":
            return "dep_copula"
        if target.head.lemma_ in LINKING:
            return "dep_denote"
    if target.head == root and 0 < target.i - root.i <= 2 and target.dep_ in ("appos", "dep", "nmod", "compound", "parataxis"):
        return "dep_appos" if target.dep_ == "appos" else "dep_prefix"
    if root.dep_ in VERB_OBJS and root.head.lemma_ == "be" and root.head.text.lower() == "being" and target.head == root.head:
        return "dep_being"
    for parent in (target.head, target.head.head):
        if parent.lemma_ in LINKING and root in parent.ancestors:
            return "dep_called"
    return None


def relation(target, root):
    """Select the first syntactic feature relation from the expert specification."""
    if target.dep_ in SUBJECT and target.head == root.head and root.dep_ in VERB_OBJS:
        return "copula" if target.head.lemma_ == "be" else "denote_obj"
    if target.head == root and target.dep_ in ("appos", "dep", "parataxis"):
        return "appos_head"
    if target.head == root and target.dep_ in ("compound", "nmod", "npadvmod"):
        return "compound_head"
    if root in target.ancestors:
        return "t_in_r_subtree"
    if target in root.ancestors:
        return "r_in_t_subtree"
    if target.head.lemma_ in LINKING and root in target.head.ancestors:
        return "prep_by"
    if target.head == root.head and target.dep_ == root.dep_:
        return "same_np"
    return "other"


def metrics(sent, target, root, phrase, rank, is_exact, num_mentions):
    """Calculate dependency, ordering, trigger and evidence features for one pair."""
    dist = abs(root.i - target.i)
    a = {node.i: j for j, node in enumerate((target, *target.ancestors))}
    path = next((a[node.i] + j for j, node in enumerate((root, *root.ancestors)) if node.i in a), len(sent))
    between = [t.text for t in sent.doc[min(root.i, target.i) + 1:max(root.i, target.i)]]
    trigger = any(token.lemma_ in CUES for token in sent)
    where = bool(re.search(r"(?:^|,)\s*where\b", sent.text, re.I))
    return {**dict.fromkeys(RELATIONS, 0), relation(target, root): 1, "dist": dist, "path": path,
            "before": int(root.i < target.i), "commas": between.count(","),
            "parentheses": sum(t in ("(", ")") for t in between),
            "trigger": int(trigger), "where": int(where), "first": int(rank == 0),
            "mention_rank": rank, "phrase_length": len(phrase.split()), "has_formula": int("$" in phrase),
            "generic_head": int(root.lemma_.lower() in GENERIC), "exact": int(is_exact),
            "target_count": num_mentions, "sentence_length": len(sent), "log1p_dist": math.log1p(dist),
            "log1p_path": math.log1p(path), "near": int(dist <= 3), "short_path": int(path <= 2)}


def noun_heads(sent):
    """Yield every noun chunk and recover a noun from placeholder-rooted chunks."""
    for chunk in sent.noun_chunks:
        if chunk.start < sent.start or chunk.end > sent.end:
            continue
        root = chunk.root
        if MARKER.fullmatch(root.text) or root.pos_ not in ("NOUN", "PROPN"):
            root = next((t for t in reversed(chunk) if t.pos_ in ("NOUN", "PROPN")
                         and not MARKER.fullmatch(t.text)), None)
        if root is not None:
            yield root, chunk


def definitions(sn, key, rank, expanded=False, *, detailed=False):
    """Get candidates and independent regex or dependency agreement evidence."""
    sent, inline = sn.doc, sn.inline
    items = sn.targets[key]
    formulas = [i for _, i, _ in items]
    targets = [sent.doc[i] for i, _, _ in items]
    exact = any(is_exact for _, _, is_exact in items)
    rules = {}
    derived = {}
    heads = list(noun_heads(sent))
    if expanded:
        known = {root.i for root, _ in heads}
        heads.extend((t, None) for t in sent if t.pos_ in ("NOUN", "PROPN") and t.i not in known
                     and not MARKER.fullmatch(t.text))
    for root, chunk in heads:
        # The placeholder itself can govern descriptive modifiers inside its
        # noun chunk. Keep those modifiers while using the real noun as head.
        tree_root = chunk.root if chunk is not None and MARKER.fullmatch(chunk.root.text) else root
        variants = [phrase_from_root(tree_root, sent)]
        if expanded and chunk is not None:
            variants.append(phrase_text(chunk.text))
        target = min(targets, key=lambda t: (abs(t.i - root.i), t.i))
        triggered = dependency_phrase(target, root) if exact else None
        for phrase in dict.fromkeys(variants):
            if not phrase:
                continue
            val = render(phrase, inline)
            derived.setdefault(val, (root, target))
            if triggered:
                rules[(triggered, val)] = .7
    if exact:
        for i in ([index for _, index, is_exact in items if is_exact] if detailed else formulas):
            z = rf"\bZsym{i}\b"
            for name, rx, confidence in RX:
                m = re.search(rx.format(z=z), sent.text, re.I)
                phrase = phrase_text(m[1]) if m else ""
                if phrase:
                    val = render(phrase, inline)
                    rules[(name, val)] = confidence
                    if expanded:
                        target = min(targets, key=lambda t: (abs(t.idx - sent[0].idx - m.start(1)), t.i))
                        nouns = [t for t in sent if t.pos_ in ("NOUN", "PROPN")
                                 and m.start(1) <= t.idx - sent[0].idx < m.end(1)
                                 and not MARKER.fullmatch(t.text)]
                        if nouns:
                            derived.setdefault(val, (nouns[-1], target))
    source = render(sent.text, inline)
    rows = [{"rule": name, "phrase": phrase, "confidence": confidence, "evidence": source,
             "sentence_index": sn.index} for (name, phrase), confidence in rules.items()]
    candidates = []
    for phrase, (root, target) in derived.items():
        feats = metrics(sent, target, root, phrase, rank, exact, len(targets))
        candidates.append({"phrase": phrase, "head": root.lemma_.lower(), "sentence_index": sn.index,
                           "paragraph": sn.paragraph, "evidence": source,
                           "marked": render(sent.text, inline, formulas), "features": feats})
        if detailed:
            selected_exact = any(i == target.i and matched for i, _, matched in items)
            candidates[-1].update(paragraph_index=sn.paragraph_index, mention_exact=selected_exact,
                                  dependency_rule=dependency_phrase(target, root) if selected_exact else None,
                                  symbol_token=target.i - sent.start, phrase_head_token=root.i - sent.start)
    return candidates, rows


def pair_candidates(index, key, matcher, expanded=False):
    """Generate sentence candidates with pair-level votes and rule agreement."""
    exact, loose = index
    selected = list((exact.get(key) or loose.get(key) or [])[:30])
    if expanded and exact.get(key):
        selected += loose.get(key, [])[:max(0, 30 - len(selected))]
    candidates, rules = [], []
    for rank, sent in enumerate(selected):
        cands, hits = definitions(sent, key, rank, expanded)
        candidates.extend(cands)
        rules.extend(hits)
    votes = Counter(row["head"] for row in candidates)
    for row in candidates:
        agreement = {r["rule"] for r in rules if matcher(row["phrase"], r["phrase"]) == 1}
        row["features"].update(n_same_head=votes[row["head"]], frac_same_head=votes[row["head"]] / len(candidates),
                               n_cands_pair=len(candidates), rule_agree=int(bool(agreement)), n_rules=len(agreement))
    return candidates, rules
