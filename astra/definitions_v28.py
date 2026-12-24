"""The final v28 dependency ownership and abstention policy."""

import re

from .meaning_features_v3 import bare_generic
from .ownership_v26 import norm_tex, span_quality


def overlap(token, start, end):
    """Check whether a token intersects a character span."""
    return token.idx < end and token.idx + len(token) > start


def phrase_head(tokens):
    """Find a unique syntactic noun head within the recorded span."""
    members = {t.i for t in tokens}

    heads = [
        t for t in tokens
        if t.head.i not in members or t.head.i == t.i
    ]

    nouns = [
        t for t in heads if t.pos_ in {"NOUN", "PROPN"}
    ]

    return nouns[0] if len(nouns) == 1 else None


def verify_relation(doc, target, head, phrase_tokens, relation):
    """Require an explicit syntactic link to the target identifier."""

    members = {t.i for t in phrase_tokens}

    if target.i in members:
        return False, "target_inside_description"

    if any(t.dep_ == "neg" for t in phrase_tokens):
        return False, "negated_description"

    if relation in {"prefix", "reverse_paren", "apposition_paren"}:

        # Direct apposition or nominal attachment.
        linked = (
            target.head.i == head.i
            and target.dep_ in {"appos", "compound", "nmod"}
        ) or (
            head.head.i == target.i
            and head.dep_ in {"appos", "compound", "nmod"}
        )

        if not linked:
            return False, "no_direct_nominal_attachment"

        # Do not transfer the meaning of an outer noun
        # across an intervening prepositional attachment.
        lo = min(target.i, head.i)
        hi = max(target.i, head.i)

        if any(
            t.pos_ == "ADP"
            for t in doc[lo + 1:hi]
        ):
            return False, "intervening_preposition"

        return True, "verified_nominal_attachment"

    if relation in {"direct", "where", "let"}:

        verb = target.head

        if target.dep_ not in {"nsubj", "nsubjpass"}:
            return False, "target_not_predicate_subject"

        if verb.lemma_.lower() not in {
            "be", "denote", "represent", "mean",
            "indicate", "describe", "refer",
            "correspond", "stand"
        }:
            return False, "unsupported_predicate"

        if head.head.i != verb.i:
            return False, "description_not_predicate_complement"

        if head.dep_ not in {"attr", "dobj", "oprd", "obj"}:
            return False, "unsupported_complement"

        if any(t.dep_ == "neg" for t in verb.children):
            return False, "negated_predicate"

        return True, "verified_subject_complement"

    if relation == "reverse_denoted":

        verb = head.head

        if head.dep_ not in {"nsubj", "nsubjpass"}:
            return False, "description_not_passive_subject"

        if verb.lemma_.lower() not in {
            "denote", "represent", "indicate",
            "label", "write", "name"
        }:
            return False, "unsupported_reverse_predicate"

        if target.head.lower_ not in {"by", "as", "with"}:
            return False, "target_not_reverse_argument"

        if target.head.head.i != verb.i:
            return False, "different_reverse_predicate"

        if any(t.dep_ == "neg" for t in verb.children):
            return False, "negated_reverse_predicate"

        return True, "verified_reverse_denotation"

    return False, "unsupported_relation"


def accept_candidate(parse, row, paragraph):
    """Check a source-aligned definition candidate using the final v28 rules."""
    symbol = row["symbol"]
    phrase = row["meaning"]
    sentence = row["placeholder_sentence"]
    a, b = row["span_in_placeholder_sentence"]

    inline = [item["latex"] for item in paragraph["inline"]]

    doc = parse(sentence)
    tokens = [t for t in doc if overlap(t, a, b)]

    head = phrase_head(tokens)

    targets = []

    for token in doc:
        marker = re.fullmatch(r"Zsym(\d+)", token.text)

        if marker:
            i = int(marker[1])

            if i < len(inline):
                if norm_tex(inline[i]) == norm_tex(symbol):
                    targets.append(token)

    quality = span_quality(phrase)

    ok = False
    reason = "unresolved"

    if bare_generic(phrase):
        reason = "generic_description"

    elif any(quality[k] for k in (
        "dangling", "property", "negated",
        "unbalanced", "ordinal_fragment",
        "citation", "verbal_start"
    )):
        reason = "invalid_description"

    elif head is None:
        reason = "no_unique_nominal_head"

    elif not targets:
        reason = "no_exact_target"

    else:
        checks = [
            verify_relation(
                doc, target, head, tokens,
                row["ownership_relation"]
            )
            for target in targets
        ]

        positive = [r for passed, r in checks if passed]

        if positive:
            ok, reason = True, positive[0]
        else:
            reason = checks[0][1]


    if ok:
        if reason not in {
            "verified_nominal_attachment",
            "verified_reverse_denotation"
        }:
            ok = False
            reason = "excluded_relation_family"

        elif head.pos_ != "NOUN":
            ok = False
            reason = "non_common_noun_head"

        elif head.lemma_.lower() in {
            "modulo", "increment", "assume"
        }:
            ok = False
            reason = "operation_not_definition"

        elif re.search(r"[=<>]\\s*$", phrase):
            ok = False
            reason = "incomplete_math_fragment"

        elif any(
            t.dep_ in {"prep", "relcl", "advcl"}
            for t in tokens
        ):
            ok = False
            reason = "complex_attachment_abstention"

        elif any(
            t.pos_ in {"VERB", "AUX"}
            for t in tokens
        ):
            ok = False
            reason = "verbal_description"

        elif not any(
            t.pos_ == "NOUN"
            for t in tokens
        ):
            ok = False
            reason = "missing_nominal_content"


    if ok:
        if any(
            re.search(
                r"\w[-\u2010\u2011]\s*$",
                sentence[:target.idx]
            )
            for target in targets
        ):
            ok = False
            reason = "compound_modifier_ambiguity"

        elif re.search(
            r"\b(?:list of symbols|symbol\s+definition|"
            r"notation table)\b",
            paragraph["text"],
            re.I
        ):
            ok = False
            reason = "flattened_notation_table_ambiguity"
    return ok, reason, head.text if head is not None else None
