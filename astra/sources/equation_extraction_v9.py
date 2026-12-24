"""Source-backed authored display fixes and gold-free capped selection."""

from collections import defaultdict
from dataclasses import replace
import re

from bs4 import BeautifulSoup

from .. import meanings
from ..equations import clean
from ..equation_structure_v8 import AuthorComparer, canonicalize, invalid_controls
from ..schema import InlineMath, TextCorpus, TextParagraph
from ..sources._macros import MacroResolver
from . import equation_extraction_v8 as html8, latex
from ._shared import CAP, presentation
from .tex_boundaries_v2 import bounded_displays

PRESENTATION_PREFIX = re.compile(r"^(?:\s|&|~|\\[!,;: ]|\\(?:quad|qquad|displaystyle|notag)(?![A-Za-z]))+")
CONTINUATION = re.compile(r"^(?:\\left\.|[=<>≤≥±]|\\(?:leq?|geq?|approx|equiv|sim|pm|mp)\b)")
ROW_BOUNDARY = re.compile(r"^(?:\\left\.|[=<>≤≥±+\-]|\\(?:leq?|geq?|approx|equiv|sim|pm|mp)\b)")


def leading(tex):
    """Expose the first mathematical token behind alignment and spacing controls."""
    return PRESENTATION_PREFIX.sub("", tex)


def native_partition(rows):
    """Preserve numbered layout while retaining explicitly attached continuations."""
    groups, pending = [], []
    for row in rows:
        prior_labels = {tag for material in pending for tag in material["labels"]}
        distinct = bool(prior_labels and row["labels"] and prior_labels.isdisjoint(row["labels"]))
        if pending and pending[-1]["labels"] and (distinct or not CONTINUATION.match(leading(row["latex"]))):
            groups.append(pending)
            pending = []
        pending.append(row)
    if pending:
        groups.append(pending)
    return groups


def attach_html_context(path, paper):
    """Rebuild paragraph, equation, and link anchors directly from the source HTML."""
    soup = BeautifulSoup(path.read_bytes(), "lxml")
    nodes = soup.find_all("p", class_="ltx_p")
    indices = {id(node): i for i, node in enumerate(nodes)}
    paragraphs, refs, previous = [], {}, {}
    for i, node in enumerate(nodes):
        par = meanings.Paragraph(node)
        links = [a["href"] for a in node.find_all("a", href=True)]
        paragraphs.append(TextParagraph(par.id, par.text, meanings.split_sentences(par.text),
            [InlineMath(m.get("alttext", ""), str(m)) for m in par.maths],
            links, meanings.in_float(node), not node.find_parent("table", class_=re.compile("ltx_equation"))))
        if par.id:
            refs[par.id] = links
            prev = node.find_previous("p", class_="ltx_p")
            if id(prev) in indices:
                previous[par.id] = indices[id(prev)]
    paper.corpus = TextCorpus(paper.corpus.paper_id, paragraphs, refs, previous)
    owners = html8.display_owners(soup)
    for record in paper.uncapped_equations:
        node = owners[record.location["container_order"] - 1]
        record.context_paragraphs = [indices.get(id(p)) if id(p) in indices and paragraphs[indices[id(p)]].use_for_meanings
                                     else None for p in meanings.equation_context(node)]
        anchors = [n.get("id") for n in node.find_all(id=True)]
        record.anchors = list(dict.fromkeys([*(i for i in [node.get("id")] if i), *record.anchors, *anchors]))
        record.audit_trail["locate_native_html_context"] = f"{sum(x is not None for x in record.context_paragraphs)} neighboring paragraphs"
    return paper


def html_paper(path, pid, checksum, *, improve=True, context=False):
    """Apply the native row repair and optionally regenerate the HTML text corpus."""
    paper = html8.extract_html(path, pid, checksum, partition=native_partition if improve else None)
    if context:
        attach_html_context(path, paper)
    return paper


def source_resolver(comparer, offset):
    """Select only definitions visible in a native TeX lexical scope."""
    scope = comparer.scope_at(offset)
    return MacroResolver(d for d in comparer.resolver.definitions
                         if d.start <= offset and scope[:len(comparer.definition_scopes[d.start])]
                         == comparer.definition_scopes[d.start])


def latex_paper(path, pid, checksum):
    """Repair demonstrably split TeX blocks with a single native numbered boundary."""
    paper = latex.extract(path, pid, checksum, guard_boundaries=True)
    env, _ = latex.prepare(path.read_text(encoding="utf-8-sig"))
    located = defaultdict(list)
    for start, end, a, b, _ in bounded_displays(env, []):
        block = (env.count("\n", 0, start) + 1, env.count("\n", 0, end) + 1)
        located[block].append((start, a, b))
    source = AuthorComparer(path)
    groups = []
    for equation in paper.uncapped_equations:
        key = (equation.location["start_line"], equation.location["end_line"])
        if groups and groups[-1][0] == key:
            groups[-1][1].append(equation)
        else:
            groups.append((key, [equation]))
    restored = []
    for key, records in groups:
        spans = located.get(key, [])
        if len(spans) != 1:
            restored.extend(records)
            if len(spans) > 1:
                paper.failures.append({"reason": "ambiguous_same_line_display_spans",
                                       "start_line": key[0], "end_line": key[1],
                                       "source_spans": [{"start_offset": start, "body_start": a, "body_end": b}
                                                        for start, a, b in spans]})
            continue
        (offset, a, b), = spans
        active = source_resolver(source, offset)
        # Multiple selected children with independent printed labels are genuine
        # sibling displays. A single tagged eqnarray with an explicit continuation
        # is corroborating evidence for preserving the physical source boundary.
        labels = list(dict.fromkeys(tag for e in records for tag in e.labels))
        rows = list(latex.split_rows(env[a:b]))
        can_merge = (len(records) > 1 and len(labels) <= 1 and any(
            ROW_BOUNDARY.match(leading(e.location["unexpanded_latex"])) for e in records[1:]))
        if can_merge:
            unexpanded = r" \\ ".join(latex.row_metadata(row)[0].strip() for _, row in rows)
            expanded = active.expand(unexpanded, source_offset=offset)
            joined = latex.standard_primes(clean(expanded.expanded))
            if not expanded.warnings and not expanded.unsupported and canonicalize(joined).key:
                record = records[0]
                loc = {**record.location, "unexpanded_latex": clean(unexpanded),
                       "expanded_macros": sorted({x["macro"] for x in expanded.applied}),
                       "source_components": [r.eq_id for r in records]}
                markup = presentation(joined)
                restored.append(replace(record, latex=joined, labels=labels, location=loc, mathml=[markup],
                    relation_mathml=[markup], anchors=list(dict.fromkeys(a for e in records for a in e.anchors)),
                    relation_anchors=list(dict.fromkeys(a for e in records for a in e.relation_anchors)),
                    audit_trail={**record.audit_trail, "preserve_single_native_display": f"{len(records)} fragments joined"}))
                continue
        for record in records:
            original = record.location.get("unexpanded_latex", record.latex)
            parsed = active.expand(original, source_offset=offset)
            text = latex.standard_primes(clean(parsed.expanded))
            if text == record.latex or parsed.warnings or parsed.unsupported or not canonicalize(text).key:
                restored.append(record)
            else:
                markup = presentation(text)
                restored.append(replace(record, latex=text, mathml=[markup], relation_mathml=[markup],
                    location={**record.location, "expanded_macros": sorted({x["macro"] for x in parsed.applied})},
                    audit_trail={**record.audit_trail, "expand_lexically_scoped_macros": f"{len(parsed.applied)} source calls"}))
    return replace(paper, equations=restored[:CAP], uncapped_equations=restored)


def quality(record):
    """Evaluate native-source completeness using only extracted evidence."""
    parsed = canonicalize(record.latex)
    return (not invalid_controls(record.latex), bool(parsed.key), bool(record.mathml),
            r"\text{?}" not in record.latex, record.reconstruction_confidence != "low",
            bool(record.labels), any(i is not None for i in record.context_paragraphs))


def select(paper, *, ranked=False):
    """Keep the per-paper cap and stable consecutive IDs under either selection policy."""
    options = paper.uncapped_equations
    by_order = list(enumerate(options))
    if ranked:
        winning = sorted(by_order, key=lambda it: (quality(it[1]), -it[0]), reverse=True)[:CAP]
        chosen = {i for i, _ in winning}
    else:
        chosen = set(range(min(CAP, len(options))))
    uid = {i: f"{paper.corpus.paper_id}-{n}" for n, i in enumerate(sorted(chosen), 1)}
    next_id = len(uid)
    capped, all_records = [], []
    for i, record in by_order:
        if i not in uid:
            next_id += 1
        eid = uid.get(i, f"{paper.corpus.paper_id}-{next_id}")
        location = {**record.location, "native_inventory_id": record.eq_id, "native_order": i + 1}
        trail = {**record.audit_trail, "cap_policy": "evidence-first" if ranked else "document order",
                 "select_max_25_document_order": f"native position {i+1}, {'selected' if i in chosen else 'uncapped only'}"}
        out = replace(record, eq_id=eid, location=location, audit_trail=trail)
        all_records.append(out)
        if i in chosen:
            capped.append(out)
    return replace(paper, equations=capped, uncapped_equations=all_records,
                   status="ok" if capped else paper.status if paper.status != "ok" else "no_displays")
