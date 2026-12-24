"""Deterministic HTML context extraction; no models, network, or reference labels.

Offsets are Unicode character offsets in a documented DOM rendering. Each rendered
piece can be replayed against an exact text, tail, or math alttext source node.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import re

from lxml import html

NOTE_CLASSES = frozenset({"ltx_note", "ltx_note_outer", "ltx_note_content",
                          "ltx_note_mark", "ltx_note_type", "footnote", "footnotes",
                          "endnote", "endnotes", "footnote-ref", "footnote-backref"})
NONPROSE_CLASSES = frozenset({"ltx_bibliography", "ltx_figure", "ltx_table", "ltx_float",
                              "ltx_equation", "ltx_equationgroup", "ltx_caption"})
ABBREVIATION = re.compile(r"\b(?:eqs?|figs?|refs?|secs?|thm|lem|prop|def|dr|prof|"
                          r"et al|e\.g|i\.e|cf|vs|resp|approx|vol|no|[A-Z])\.$", re.I)
SCIENTIFIC = re.compile(r"\b(?:defin\w*|denot\w*|represent\w*|describ\w*|measur\w*|"
                        r"minimiz\w*|maximiz\w*|probabilit\w*|distribution|energy|loss|"
                        r"objective|constraint|bound|conserv\w*|satisf\w*|assum\w*|"
                        r"condition\w*|where|with|given|valid|holds|yields|express\w*)\b", re.I)
CONNECTOR = re.compile(r"(?:(?:and|where|with|then|thus|hence|so|we|have|obtain|that|it|"
                       r"follows|as|the|following|is|given|by|for|example|there|are|indeed)"
                       r"\b[\s,:;.!?]*)+", re.I)
GROUP_LANGUAGE = re.compile(r"\b(?:equations|relations|functions|quantities|coefficients|"
                            r"replacements|elements|system|coupled|both)\b", re.I)
DEFINITION = re.compile(r"^\s*(?:where|with|here|in which|in these|in both)\b", re.I)


def classes(node):
    """Return exact class tokens, avoiding accidental substring exclusions."""
    return set((node.get("class") or "").split())


def excluded(node, ancestors=False):
    """Recognize structural notes, floats, scripts and non-prose regions."""
    for element in (node, *node.iterancestors()) if ancestors else (node,):
        if not isinstance(element.tag, str):
            return True
        role = set(element.get("role", "").split())
        if classes(element) & (NOTE_CLASSES | NONPROSE_CLASSES):
            return True
        if role & {"doc-footnote", "doc-endnote", "doc-noteref", "doc-bibliography"}:
            return True
        if element.get("role") in {"footnote", "endnote"}:
            return True
        if element.tag in {"script", "style", "nav"} or element.get("aria-hidden") == "true":
            return True
    return False


@dataclass
class Rendered:
    """Rendered text with reversible piece mapping and structural exclusions."""
    text: str = ""
    pieces: list = field(default_factory=list)
    links: dict = field(default_factory=dict)
    exclusions: list = field(default_factory=list)


def render(paragraph):
    """Render exact prose and complete math while excluding note subtrees.

    Text outside a removed node, including its tail, is retained verbatim. Math
    delimiters are the only synthesized characters and are explicitly marked.
    """
    result = Rendered()
    tree = paragraph.getroottree()
    chunks = []
    position = 0

    def add(value, node, source_field, synthetic=False):
        """Append one source-addressable piece without normalizing its content."""
        nonlocal position
        if value:
            result.pieces.append(dict(start=position, end=position + len(value),
                                      xpath=tree.getpath(node), field=source_field,
                                      synthetic=synthetic, value=value))
            chunks.append(value)
            position += len(value)

    def walk(node):
        """Traverse in document order, treating each math node as an atom."""
        if excluded(node):
            result.exclusions.append(dict(xpath=tree.getpath(node), classes=sorted(classes(node)),
                                          role=node.get("role"), reason="structural_nonprose"))
            return
        start = position
        if node.tag.rsplit("}", 1)[-1] == "math":
            value = node.get("alttext")
            if not value:
                add("�", node, "missing_math", True)
                return
            add("$", node, "math_open", True)
            add(value, node, "alttext")
            add("$", node, "math_close", True)
            return
        add(node.text, node, "text")
        for child in node:
            walk(child)
            add(child.tail, child, "tail")
        if node.tag == "a" and node.get("href"):
            result.links[node] = (start, position)

    if excluded(paragraph, ancestors=True):
        result.exclusions.append(dict(xpath=tree.getpath(paragraph), reason="nonprose_ancestor"))
    else:
        walk(paragraph)
    result.text = "".join(chunks)
    return result


def replay(tree, rendered):
    """Verify every mapped piece against the DOM, including inserted delimiters."""
    chunks = []
    offset = 0
    for piece in rendered.pieces:
        nodes = tree.xpath(piece["xpath"])
        if len(nodes) != 1 or piece["start"] != offset:
            raise ValueError("nonunique node or discontinuous provenance")
        node = nodes[0]
        name = piece["field"]
        if name in {"math_open", "math_close"}:
            value = "$"
        elif name == "missing_math":
            value = "�" if not node.get("alttext") else None
        elif name == "alttext":
            value = node.get(name)
        else:
            value = getattr(node, name)
        if value != piece["value"] or piece["end"] != offset + len(value):
            raise ValueError("DOM source piece mismatch")
        chunks.append(value)
        offset = piece["end"]
    if "".join(chunks) != rendered.text:
        raise ValueError("rendered source mismatch")
    return True


def math_end(text, start):
    """Find a complete math atom and validate braces and environment pairs.

    Return None for malformed or unclosed math. Literal escaped dollar signs do
    not terminate an atom. Round/square math fences may intentionally be mixed.
    """
    opener = "$$" if text.startswith("$$", start) else text[start:start + 2] if text.startswith((r"\(", r"\["), start) else "$"
    closer = {"$$": "$$", "$": "$", r"\(": r"\)", r"\[": r"\]"}[opener]
    i = start + len(opener)
    braces = 0
    environments = []
    left_right = 0
    while i < len(text):
        if text.startswith(closer, i):
            return i + len(closer) if not braces and not environments and not left_right else None
        if text[i] == "\\":
            env = re.match(r"\\(begin|end)\{([^{}]+)\}", text[i:])
            if env:
                if env[1] == "begin":
                    environments.append(env[2])
                elif not environments or environments.pop() != env[2]:
                    return None
                i += env.end()
                continue
            fence = re.match(r"\\(left|right)\b", text[i:])
            if fence:
                left_right += 1 if fence[1] == "left" else -1
                if left_right < 0:
                    return None
            command = re.match(r"\\(?:[A-Za-z]+|.)", text[i:], re.S)
            if not command:
                return None
            i += command.end()
            continue
        if text[i] == "{":
            braces += 1
        elif text[i] == "}":
            braces -= 1
            if braces < 0:
                return None
        elif text[i] == "$":
            return None  # mismatched dollar delimiter inside backslash math
        i += 1
    return None


def spans(text):
    """Yield intact sentence spans with math, parentheses and abbreviations protected.

    A malformed suffix is withheld, while complete earlier sentences remain
    available. Paragraph-final display introductions remain whole adjuncts.
    """
    start = len(text) - len(text.lstrip())
    i = start
    stack = []
    while i < len(text):
        c = text[i]
        if c == "$" or text.startswith((r"\(", r"\["), i):
            end = math_end(text, i)
            if end is None:
                return
            i = end
            continue
        if c == "\\":
            if i + 1 == len(text) or text.startswith((r"\)", r"\]"), i):
                return
            i += 2
            continue
        if c in "([{":
            stack.append(c)
        elif c in ")]}":
            if not stack or stack.pop() != dict(zip(")]}", "([{"))[c]:
                return
        if not stack and c in ".?!":
            j = i + 1
            while j < len(text) and text[j] in '\"”’':
                j += 1
            boundary = j == len(text) or text[j].isspace()
            abbreviation = c == "." and ABBREVIATION.search(text[start:i + 1])
            decimal = c == "." and i and i + 1 < len(text) and text[i-1].isdigit() and text[i+1].isdigit()
            if boundary and not abbreviation and not decimal:
                yield start, j
                start = j
                while start < len(text) and text[start].isspace():
                    start += 1
                i = start
                continue
        i += 1
    end = len(text.rstrip())
    if not stack and start < end:
        yield start, end


def well_formed(text):
    """Check that segmentation reaches the end without unmatched mathematics."""
    result = list(spans(text or ""))
    return bool(result) and result[-1][1] == len(text.rstrip()) and "�" not in text


def math_tokens(text):
    """Extract exact lexical math identifiers for conservative relevance signals."""
    ignore = {"left", "right", "frac", "sqrt", "begin", "end", "text", "mathrm", "mathbf",
              "mathbb", "mathcal", "displaystyle", "sum", "prod", "int", "quad", "qquad"}
    return {m for m in re.findall(r"\\[A-Za-z]+|[A-Za-z](?:_[A-Za-z0-9]+)?", text)
            if m.lstrip("\\") not in ignore}


def overlap(text, equation):
    """Count identifier overlap only in math spans, never in ordinary words."""
    atoms = re.findall(r"\$([^$]+)\$", text)
    return len(set().union(*(math_tokens(a) for a in atoms)) & math_tokens(equation)) if atoms else 0


def sentences(rendered, index, links):
    """Attach exact native links and source-piece ranges to each sentence."""
    result = []
    for a, b in spans(rendered.text):
        refs = [dict(links[node], start=i - a, end=j - a)
                for node, (i, j) in rendered.links.items()
                if node in links and a <= i < j <= b]
        result.append(dict(text=rendered.text[a:b], paragraph=index, start=a, end=b,
                           links=refs, source_piece_indices=[k for k, p in enumerate(rendered.pieces)
                                                           if p["start"] < b and p["end"] > a]))
    return result


def native_groups(doc, rows):
    """Group equation rows by an actual unambiguous equationgroup DOM ancestor."""
    by_id = defaultdict(list)
    for node in doc.xpath("//*[@id]"):
        by_id[node.get("id")].append(node)
    groups = {}
    for row in rows:
        ids = [row["location"].get("container_id"), *row["location"].get("math_ids", [])]
        hits = set()
        for ident in filter(None, ids):
            if len(by_id[ident]) != 1:
                continue
            node = by_id[ident][0]
            for ancestor in (node, *node.iterancestors()):
                if "ltx_equationgroup" in classes(ancestor):
                    hits.add(doc.getpath(ancestor))
                    break
        groups[row["eq_id"]] = next(iter(hits)) if len(hits) == 1 else None
    return groups


def build_paper(path, rows, selected, paragraphs, resolver):
    """Build local and reference candidates using frozen native occurrence IDs."""
    doc = html.parse(str(path), html.HTMLParser(encoding="utf-8", no_network=True))
    nodes = doc.xpath('//p[contains(concat(" ",normalize-space(@class)," ")," ltx_p ")]')
    if len(nodes) != len(paragraphs):
        raise ValueError("paragraph registration drift")
    # The complete native inventory, including beyond-cap equations, owns anchors.
    lookup = {str(sorted(r["location"].items())): r for r in rows}
    mapping = {}
    for row in selected:
        native = lookup[str(sorted(row["location"].items()))]
        if native["latex"] != row["latex"] or native["eq_id"] in mapping:
            raise ValueError("native occurrence drift")
        mapping[native["eq_id"]] = row["eq_id"]
    logs = resolver.resolve_links(doc, path.name, rows, paragraphs, set(mapping))
    anchors = doc.xpath("//a[@href]")
    link_map = {anchors[x["link_order"] - 1]: x for x in logs}
    groups = native_groups(doc, rows)
    by_native = {r["eq_id"]: r for r in rows}
    before, after = defaultdict(set), defaultdict(set)
    for row in rows:
        a, b = row["context_paragraphs"]
        if a is not None:
            before[a].add(row["eq_id"])
        if b is not None:
            after[b].add(row["eq_id"])
    all_sentences, source = {}, {}
    for i, (node, registered) in enumerate(zip(nodes, paragraphs)):
        if node.get("id") != registered["id"]:
            raise ValueError("paragraph ID drift")
        rendered = render(node)
        replay(doc, rendered)
        source[i] = dict(text=rendered.text, xpath=doc.getpath(node), id=registered["id"],
                         pieces=rendered.pieces, exclusions=rendered.exclusions)
        if registered["in_float"] or not registered["use_for_meanings"]:
            all_sentences[i] = []
        else:
            all_sentences[i] = sentences(rendered, i, link_map)
    referenced = defaultdict(list)
    for ss in all_sentences.values():
        for sentence in ss:
            for target in {x["target"] for x in sentence["links"]} & mapping.keys():
                referenced[target].append(sentence)

    def ownership(sentence, native, owners, role):
        """License exact targets, unique adjacency, or relevant native groups."""
        targets = {link["target"] for link in sentence["links"]}
        if targets:
            if targets == {native}:
                return True, "native_reference"
            if None in targets or native not in targets:
                return False, "foreign_or_unresolved_reference"
            group = groups[native]
            if group and all(groups.get(t) == group for t in targets):
                return True, "native_group_reference"
            return False, "multiple_unrelated_targets"
        if role == "reference":
            return False, "no_native_target"
        if len(owners) == 1:
            return True, "unique_adjacent_occurrence"
        group = groups[native]
        if group and all(groups.get(t) == group for t in owners):
            if GROUP_LANGUAGE.search(sentence["text"]) or overlap(sentence["text"], by_native[native]["latex"]):
                return True, "relevant_native_group"
        return False, "uncertain_shared_adjacency"

    evidence = {}
    for native, eid in mapping.items():
        row = by_native[native]
        a, b = row["context_paragraphs"]
        items = []
        for role, pi, owners in (("lead", a, before[a]), ("following", b, after[b])):
            ss = all_sentences.get(pi, [])
            # Every sentence in the immediately adjacent paragraph is considered;
            # ranking, not insertion order, determines the finite output budget.
            for j, sentence in enumerate(ss):
                own, reason = ownership(sentence, native, owners, role)
                distance = len(ss) - j - 1 if role == "lead" else j
                items.append(dict(sentence, role=role, owned=own, ownership=reason,
                                  distance=distance, shared=len(owners) > 1,
                                  overlap=overlap(sentence["text"], row["latex"])))
        for sentence in referenced[native]:
            own, reason = ownership(sentence, native, set(), "reference")
            items.append(dict(sentence, role="reference", owned=own, ownership=reason,
                              shared=reason == "native_group_reference", distance=0,
                              overlap=overlap(sentence["text"], row["latex"])))
        evidence[eid] = dict(native_id=native, group=groups[native], location=row["location"],
                             source_track="html_experiment", items=items,
                             paragraphs={str(i): source[i] for i in sorted({s["paragraph"] for s in items})})
    return evidence, logs, sum(len(v["exclusions"]) for v in source.values())


def score(item):
    """Rank using declared, fixed evidence signals and stable source tie breakers."""
    text = item["text"]
    value = 5 * min(item.get("overlap", 0), 3) + 3 * min(len(SCIENTIFIC.findall(text)), 3)
    value += 5 if DEFINITION.search(text) else 0
    value += 8 if item["ownership"] == "native_reference" else 0
    value += 4 if item["role"] == "lead" and item.get("distance", 0) == 0 else 0
    value -= min(item.get("distance", 0), 4)
    return (-value, item["paragraph"], item["start"], item["end"], item["role"])


def select(items, preferred=110, maximum=180):
    """Select intact source spans; abstain rather than truncate any sentence."""
    kept, audit, seen, text_seen = [], [], set(), set()
    used = 0
    for item in sorted(items, key=score):
        text = item["text"]
        key = (item["paragraph"], item["start"], item["end"])
        words = len(text.split())
        complete = bool(re.search(r'[.!?][\"”’]*$', text.rstrip()))
        introduction = item["role"] == "lead" and item.get("distance", 0) == 0
        reason = None
        if not item["owned"]:
            reason = "unresolved_owner"
        elif not well_formed(text):
            reason = "malformed_math_or_group"
        elif CONNECTOR.fullmatch(text.strip()) or len(re.findall(r"[^\W\d_]+", text)) < 3:
            reason = "connector_only"
        elif not complete and not introduction:
            reason = "incomplete_sentence"
        elif not SCIENTIFIC.search(text) and not item.get("overlap") and not introduction:
            reason = "weak_scientific_evidence"
        elif key in seen or text in text_seen:
            reason = "duplicate"
        elif used + words > preferred and (kept or words > maximum):
            reason = "whole_sentence_budget"
        if reason is None:
            kept.append(item)
            used += words
            seen.add(key)
            text_seen.add(text)
        audit.append(dict(paragraph=item["paragraph"], start=item["start"], end=item["end"],
                          role=item["role"], ownership=item["ownership"], score=-score(item)[0],
                          decision=reason or "included", complete_sentence=complete,
                          display_introduction=not complete and introduction))
    # Emit selected sentences in source order. Ellipses explicitly mark omitted
    # regions; they are not represented as an authored connective.
    kept.sort(key=lambda x: (x["paragraph"], x["start"], x["end"]))
    return " … ".join(x["text"] for x in kept) or None, kept, audit


def verify_selected(evidence, selected, value):
    """Verify exact source slices and the complete selected-span concatenation."""
    for item in selected:
        text = evidence["paragraphs"][str(item["paragraph"])]["text"]
        if text[item["start"]:item["end"]] != item["text"]:
            raise ValueError("selected source span mismatch")
    if (" … ".join(x["text"] for x in selected) or None) != value:
        raise ValueError("selected output mismatch")
    return True
