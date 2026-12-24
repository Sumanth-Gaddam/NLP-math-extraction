"""Resolve native arXiv equation hyperlinks and occurrence identities."""

from collections import Counter, defaultdict
import re
from urllib.parse import unquote, urlsplit


NUMBER = re.compile(r"(?:Eq(?:uation)?\.?\s*)?\(?([A-Za-z]?\d+(?:[.·]\d+)*[a-z]?)\)?", re.I)


EQUATION_CLASS = {"ltx_equation", "ltx_equationgroup", "ltx_eqn_row"}


FLOAT_CLASS = {"ltx_figure", "ltx_table", "ltx_float", "ltx_bibliography"}


def classes(node):
    """Return the LaTeXML class tokens of a native node."""
    return set(node.get("class", "").split())


def local_fragment(href, filename):
    """Accept fragment links and explicit arXiv links to this exact HTML version."""
    try:
        split = urlsplit(href)
    except ValueError:
        return None
    if not split.fragment or split.query or split.scheme not in ("", "http", "https"):
        return None
    if split.netloc and split.netloc != "arxiv.org":
        return None
    if split.path:
        expected = filename.removesuffix(".html").replace("_v", "v")
        if split.path not in {filename, f"/html/{expected}"}:
            return None
    return unquote(split.fragment)


def anchor_index(records, paragraphs):
    """Index all native equation anchors and nearby source paragraphs before capping."""
    owners, context = defaultdict(set), defaultdict(set)
    for record in records:
        eid = record["eq_id"]
        loc = record["location"]
        anchors = [*record["anchors"], *record["relation_anchors"], *loc.get("math_ids", ()),
                   loc.get("container_id")]
        for anchor in filter(None, anchors):
            owners[anchor].add(eid)
        for i in record["context_paragraphs"]:
            if i is not None and not paragraphs[i].get("in_float"):
                context[paragraphs[i]["id"]].add(eid)
    return owners, context


def choose_target(nodes, fragment, owners, title, label, rows):
    """Resolve a row-specific target and withhold nonunique native links."""
    if len(nodes) > 1:
        return "duplicate_native_dom_id", None, sorted(owners.get(fragment, ()))
    if not nodes:
        return "dangling_equation_fragment", None, sorted(owners.get(fragment, ()))
    matches = set(owners.get(fragment, ()))
    if not matches:
        for node in nodes[0].iterancestors():
            if matches := set(owners.get(node.get("id"), ())):
                break
    if len(matches) > 1 and (number := NUMBER.fullmatch(label)):
        labelled = {eid for eid in matches if number[1].casefold() in
                    {str(x).strip("() ").casefold() for x in rows[eid]["labels"]}}
        if len(labelled) == 1:
            return "resolved_by_native_anchor_and_printed_number", next(iter(labelled)), sorted(matches)
    if len(matches) == 1:
        return "resolved_native_anchor", next(iter(matches)), sorted(matches)
    return ("ambiguous_equation_target" if matches else "unmapped_equation_target"), None, sorted(matches)


def choose_query(anchor, owners, context):
    """Bind the citing link to a unique native display or its registered paragraph."""
    for node in anchor.iterancestors():
        cls = classes(node)
        ident = node.get("id")
        if cls & FLOAT_CLASS:
            return "query_inside_non_equation_float", None, None, []
        if node.tag in {"math", "tr", "tbody", "table", "div", "span"} and ident in owners:
            ids = sorted(owners[ident])
            return ("native_display_link" if len(ids) == 1 else "ambiguous_native_query"), (
                ids[0] if len(ids) == 1 else None), ident, ids
        if ident in context:
            ids = sorted(context[ident])
            return ("registered_context_link" if len(ids) == 1 else "ambiguous_query_context"), (
                ids[0] if len(ids) == 1 else None), ident, ids
    return "no_registered_query_occurrence", None, None, []


def resolve_links(doc, filename, records, paragraphs, capped):
    """Resolve actual source hyperlinks, retaining all equation-link exclusions."""
    owners, contexts = anchor_index(records, paragraphs)
    rows = {r["eq_id"]: r for r in records}
    by_id = defaultdict(list)
    for node in doc.xpath("//*[@id]"):
        by_id[node.get("id")].append(node)
    audit = []
    for order, anchor in enumerate(doc.xpath("//a[@href]"), 1):
        href = anchor.get("href")
        fragment = local_fragment(href, filename)
        title = anchor.get("title", "")
        if fragment is None:
            continue
        nodes = by_id.get(fragment, [])
        is_equation = fragment in owners or re.match(r"^Equations?\b", title, re.I) or any(
            classes(node) & EQUATION_CLASS for hit in nodes for node in (hit, *hit.iterancestors())
        )
        if not is_equation:
            continue
        # A native "reference" class or an explicit equation label must mark the link.
        label = " ".join(anchor.text_content().split())
        if "ltx_ref" not in classes(anchor) and not NUMBER.fullmatch(label) and not title.startswith("Equation"):
            continue
        ts, target, tm = choose_target(nodes, fragment, owners, title, label, rows)
        qs, query, context, qm = choose_query(anchor, owners, contexts)
        status = (ts if target is None else qs if query is None else "self_reference" if query == target
                  else "not_both_in_capped_inventory" if query not in capped or target not in capped else "eligible")
        audit.append({"link_order": order, "href": href, "fragment": fragment, "visible_link_text": label,
                      "link_title": title, "query": query, "target": target, "query_context_id": context,
                      "target_resolution": ts, "target_candidates": tm, "query_resolution": qs,
                      "query_candidates": qm, "status": status})
    return audit


def structural_members(rows, parse):
    """Group each complete mathematical signature before checking the cap."""
    groups, statuses = defaultdict(list), {}
    for record in rows:
        expression = parse(record)
        if expression.error or not expression.key:
            statuses[record["eq_id"]] = {"status": "unparseable", "reason": expression.error,
                                          "unknown_macros": list(expression.unknown)}
        elif expression.unknown:
            statuses[record["eq_id"]] = {"status": "unknown_commands", "unknown_macros": list(expression.unknown)}
        else:
            groups[expression.key].append(record)
    return groups, statuses


def unique_matches(html_groups, latex_groups, html_status, latex_status):
    """Align only structural signatures occurring once in each native inventory."""
    matches = []
    for groups, other, statuses in ((html_groups, latex_groups, html_status), (latex_groups, html_groups, latex_status)):
        for key, rows in groups.items():
            peers = other.get(key, [])
            if len(rows) == len(peers) == 1:
                continue
            status = "ambiguous_repeated_math" if len(rows) > 1 or len(peers) > 1 else "no_structural_counterpart"
            for row in rows:
                statuses[row["eq_id"]] = {"status": status, "same_format_count": len(rows),
                                            "other_format_candidates": [a["eq_id"] for a in peers]}
    for key, left in html_groups.items():
        right = latex_groups.get(key, [])
        if len(left) == len(right) == 1:
            matches.append((left[0], right[0]))
    return matches
