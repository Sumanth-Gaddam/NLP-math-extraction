"""Source-only candidate features and lexical evaluation for the v6 experiment."""
from collections import Counter, defaultdict
from functools import lru_cache
import math
import re
import unicodedata

from .evaluate import content_tokens
from .meaning_candidates import definitions, render

BARE_TYPES = frozenset("""
    algorithm array bound constant distribution element equation expression factor formula formulae function
    group index indices input item label layer letter limit list loss map mapping matrix matrices measure method model
    name number object operator output parameter point probability property quantity rate relation
    result sample scalar sequence set solution state symbol term thing threshold time type value
    variable vector weight
""".split())
CONTRASTS = (
    (("train", "training"), ("validation", "validating", "dev"), ("test", "testing")),
    (("upper",), ("lower",)),
    (("prior",), ("posterior",)),
    (("minimum", "minimal", "min"), ("maximum", "maximal", "max")),
    (("positive",), ("negative",)),
    (("forward",), ("backward",)),
    (("left",), ("right",)),
    (("true",), ("false",)),
    (("input",), ("output",)),
    (("local",), ("global",)),
    (("even",), ("odd",)),
    (("discrete",), ("continuous",)),
    (("real",), ("imaginary",)),
    (("source",), ("target",)),
    (("mean", "average"), ("median",)),
    (("normalized", "normalised"), ("unnormalized", "unnormalised")),
    (("conditional",), ("unconditional",)),
)
STRENGTH = {
    "re_denotes": 4, "re_denoted_by": 4, "dep_denote": 4, "dep_called": 4,
    "re_let": 3, "re_is": 3, "dep_copula": 3, "dep_being": 3, "re_colon": 3,
    "dep_appos": 2, "dep_prefix": 1, "re_prefix": 1,
}
FEATURE_GROUPS = {
    "definition": ("definition_", "pattern_"),
    "mention": ("mention_", "proximity_"),
    "support": ("support_",),
    "competition": ("competition_",),
}


@lru_cache(maxsize=16384)
def words(phrase):
    """Return Unicode-aware word forms, joining explicit non- modifiers."""
    plain = re.sub(r"\$[^$]*\$", " ", phrase).casefold()
    plain = re.sub(r"\b(non|un)[-‐‑–](?=\w)", r"\1", plain)
    return tuple(re.findall(r"[^\W\d_]+", plain))


@lru_cache(maxsize=16384)
def bare_generic(phrase):
    """Reject standalone type words and unqualified generic type phrases."""
    value = list(words(phrase))
    while value and value[0] in {"a", "an", "the", "this", "that", "some", "any"}:
        value.pop(0)
    if "$" in phrase or not value:
        return not value
    if tuple(value) in {("real", "number"), ("positive", "integer"), ("scalar", "value"),
                        ("random", "variable"), ("real", "scalar"), ("arbitrary", "constant")}:
        return True
    if len(value) != 1:
        return False
    form = value[0]
    return (form in BARE_TYPES or form.removesuffix("s") in BARE_TYPES
            or form.removesuffix("es") in BARE_TYPES
            or (form.endswith("ies") and form[:-3] + "y" in BARE_TYPES))


@lru_cache(maxsize=16384)
def modifier_signature(phrase):
    """Record the modifier alternatives present for each contrast family."""
    tokens = set(words(phrase))
    groups = tuple(frozenset(i for i, synonyms in enumerate(group) if tokens.intersection(synonyms))
                   for group in CONTRASTS)
    negated = frozenset(token[3:] for token in tokens if token.startswith("non") and len(token) > 5)
    return groups, frozenset(tokens), negated


def contradictory(first, second):
    """Flag opposing modifiers, including a direct non-prefixed opposition."""
    a, aw, an = modifier_signature(first)
    b, bw, bn = modifier_signature(second)
    return any(x and y and x != y for x, y in zip(a, b)) or bool(an & bw or bn & aw)


def strict_match(prediction, reference):
    """Apply a stricter lexical match with generic and modifier rejection."""
    if bare_generic(prediction) or contradictory(prediction, reference):
        return 0.0
    a, b = legacy_tokens(prediction), legacy_tokens(reference)
    shared = len(a & b)
    if shared and 2 * shared >= max(len(a), len(b)):
        return 1.0
    return .5 if shared else 0.0


@lru_cache(maxsize=16384)
def legacy_tokens(phrase):
    """Cache the original matcher's content tokens for pair-local comparisons."""
    return frozenset(content_tokens(phrase))


def phrase_key(phrase):
    """Normalize prose spacing and case while preserving mathematical spelling."""
    chunks = re.split(r"(\$[^$]*\$)", unicodedata.normalize("NFC", phrase))
    return "".join(part if i % 2 else " ".join(part.casefold().split())
                   for i, part in enumerate(chunks))


def sentence_key(evidence):
    """Deduplicate repeated renderings of the same source sentence."""
    return phrase_key(evidence)


def definition_strength(candidate, sentence_rules):
    """Measure evidence attached to the candidate and its own mention."""
    strength = STRENGTH.get(candidate["dependency_rule"], 0)
    phrase = candidate["phrase"]
    for rule in sentence_rules:
        if rule["rule"].startswith("re_") and phrase_key(phrase) == phrase_key(rule["phrase"]):
            strength = max(strength, STRENGTH.get(rule["rule"], 0))
    return strength


def prepare_pair(index, key, pattern=None):
    """Aggregate a fixed expanded v6 pool and preserve each support sentence."""
    exact, loose = (part.get(key, []) for part in index)
    mentions = sorted((*exact, *loose), key=lambda sent: sent.index)
    selected = list(exact[:30]) + list(loose[:max(0, 30 - len(exact))])
    first = {sent.index: i for i, sent in enumerate(mentions)}
    candidates, rules = [], []
    for rank, sent in enumerate(selected):
        rows, hits = definitions(sent, key, rank, expanded=True, detailed=True)
        for row in rows:
            row["strength"] = definition_strength(row, hits)
            row["true_mention_rank"] = first[sent.index]
        candidates.extend(rows)
        rules.extend(hits)

    grouped, head_votes, head_sentences = defaultdict(list), Counter(), defaultdict(set)
    unique_rules = {(hit["rule"], hit["phrase"]): legacy_tokens(hit["phrase"]) for hit in rules}
    for row in candidates:
        head_votes[row["head"]] += 1
        if not bare_generic(row["phrase"]):
            grouped[phrase_key(row["phrase"])].append(row)
            head_sentences[row["head"]].add(sentence_key(row["evidence"]))

    supports = {phrase: len({sentence_key(row["evidence"]) for row in rows})
                for phrase, rows in grouped.items()}
    distinct_mentions = len({sentence_key(render(sent.doc.text, sent.inline)) for sent in selected})
    strongest = {phrase: max(row["strength"] for row in rows) for phrase, rows in grouped.items()}
    by_head = defaultdict(list)
    for phrase, rows in grouped.items():
        by_head[rows[0]["head"]].append(phrase)
    rivals = sorted(supports, key=lambda phrase: (-supports[phrase], phrase))[:2]
    result = []
    for phrase, rows in sorted(grouped.items()):
        best = min(rows, key=lambda row: (-row["strength"], -int(row["mention_exact"]),
                                          row["features"]["dist"], row["features"]["path"],
                                          row["sentence_index"], row["phrase"]))
        variants = {}
        for row in sorted(rows, key=lambda r: (r["sentence_index"], r["phrase"])):
            variants.setdefault(sentence_key(row["evidence"]), row)
        variants[sentence_key(best["evidence"])] = best
        evidence = [{field: row[field] for field in ("phrase", "evidence", "sentence_index", "paragraph",
                     "paragraph_index", "mention_exact", "strength", "symbol_token", "phrase_head_token")}
                    for row in sorted(variants.values(), key=lambda row: row["sentence_index"])]
        tokens = legacy_tokens(best["phrase"])
        matched_rules = {rule for (rule, _), other in unique_rules.items()
                         if (n := len(tokens & other)) and n * 2 >= min(len(tokens), len(other))
                         and n * 4 >= max(len(tokens), len(other))}
        base = {**best["features"], "n_same_head": head_votes[best["head"]],
                "frac_same_head": head_votes[best["head"]] / len(candidates),
                "n_cands_pair": len(candidates), "rule_agree": int(bool(matched_rules)),
                "n_rules": len(matched_rules)}
        # The expanded variant replaces duplicate-sensitive legacy votes with
        # sentence counts and uses the actual closest mention's exactness.
        extra_base = {**base, "n_same_head": len(head_sentences[best["head"]]),
                      "frac_same_head": len(head_sentences[best["head"]]) / distinct_mentions,
                      "n_cands_pair": len(grouped), "exact": int(best["mention_exact"])}
        other = next((p for p in rivals if p != phrase), None)
        competing = supports.get(other, 0)
        conflicts = [p for p in by_head[rows[0]["head"]] if p != phrase and strongest[p] >= 2
                     and contradictory(phrase, p)]
        distinct_support = supports[phrase]
        has_pattern = bool(pattern)
        expanded = {
            "definition_strength": strongest[phrase],
            "definition_sentences": sum(row["strength"] >= 3 for row in evidence),
            "definition_named_rules": sum(STRENGTH.get(rule, 0) >= 3 for rule in matched_rules),
            "pattern_present": int(has_pattern),
            "pattern_agreement": int(has_pattern and strict_match(best["phrase"], pattern) == 1),
            "pattern_conflict": int(has_pattern and contradictory(best["phrase"], pattern)),
            "mention_exact_sentences": sum(row["mention_exact"] for row in evidence),
            "mention_loose_sentences": sum(not row["mention_exact"] for row in evidence),
            "mention_near_first": int(min(row["true_mention_rank"] for row in rows) <= 2),
            "mention_first_rank": math.log1p(min(row["true_mention_rank"] for row in rows)),
            "proximity_min_distance": min(row["features"]["dist"] for row in rows),
            "proximity_min_dependency_path": min(row["features"]["path"] for row in rows),
            "support_sentences": distinct_support,
            "support_normalized_frequency": distinct_support / distinct_mentions,
            "competition_max_support": competing,
            "competition_support_advantage": distinct_support - competing,
            "competition_conflicting_definitions": len(conflicts),
            "competition_conflicting_support": max((supports[p] for p in conflicts), default=0),
        }
        result.append({**best, "features": base, "expanded_base": extra_base, "expanded": expanded,
                       "support": evidence})
    return result


def feature_vector(candidate, variant):
    """Select the historical, expanded, or one feature-group ablation."""
    if variant == "legacy":
        return candidate["features"]
    removed = FEATURE_GROUPS[variant.removeprefix("without_")] if variant.startswith("without_") else ()
    extra = {key: value for key, value in candidate["expanded"].items() if not key.startswith(removed)}
    return {**candidate["expanded_base"], **extra}
