"""Check native reference identity and strict cross-format alignment."""

from lxml import html

from astra.equation_structure_v8 import canonicalize
from astra.html_reference_v14 import local_fragment, resolve_links, structural_members, unique_matches


def equation(eid, anchors, contexts=(), labels=(), latex="x=y"):
    """Build the minimum v9 locator shape used by the hyperlink resolver."""
    return {"eq_id": eid, "anchors": anchors, "relation_anchors": [], "context_paragraphs": contexts,
            "labels": labels, "location": {"container_id": anchors[0] if anchors else None}, "latex": latex}


def test_native_equation_row_and_context_link():
    """Resolve the authored target row ID rather than selecting its parent arbitrarily."""
    source = html.fromstring('<p id="p"><a class="ltx_ref" href="#eq2">(2)</a></p>'
                             '<table class="ltx_equationgroup" id="group"><tr id="eq2"><td>x</td></tr></table>')
    equations = [equation("query", ["eq1"], [0]), equation("target", ["group", "eq2"], labels=["2"])]
    row, = resolve_links(source, "paper_v1.html", equations, [{"id": "p"}], {"query", "target"})
    assert (row["status"], row["query"], row["target"]) == ("eligible", "query", "target")


def test_ambiguous_group_and_ambiguous_query_context():
    """Retain competing group and citing paragraph owners as exclusions."""
    source = html.fromstring('<p id="p"><a class="ltx_ref" href="#group">there</a>'
                             '<a class="ltx_ref" href="#eq2">2</a></p>'
                             '<table id="group"><tr id="eq2"><td>x</td></tr></table>')
    records = [equation("q", ["q"], [0]), equation("q2", ["q2"], [0]),
               equation("b", ["group", "eq2"], labels=["2"]), equation("c", ["group"], labels=["3"])]
    a, b = resolve_links(source, "paper_v1.html", records, [{"id": "p"}], {"q", "q2", "b", "c"})
    assert a["status"] == "ambiguous_equation_target"
    assert a["target_candidates"] == ["b", "c"]
    assert b["status"] == "ambiguous_query_context"
    assert b["query_candidates"] == ["q", "q2"]


def test_numbered_group_only_resolves_unique_authored_number():
    """Use printed labels to disambiguate a group only when exactly one owner agrees."""
    source = html.fromstring('<p id="p"><a class="ltx_ref" href="#group">(3)</a></p>'
                             '<table id="group"><tr><td>math</td></tr></table>')
    records = [equation("q", ["q"], [0]), equation("b", ["group"], labels=["2"]), equation("c", ["group"], labels=["3"])]
    row, = resolve_links(source, "paper_v1.html", records, [{"id": "p"}], {"q", "b", "c"})
    assert row["target"] == "c"
    assert row["target_resolution"] == "resolved_by_native_anchor_and_printed_number"


def test_duplicate_native_id_and_uncapped_target():
    """Keep ambiguous DOM IDs and cap exclusions distinct from relevant links."""
    source = html.fromstring('<p id="p"><a class="ltx_ref" href="#d">1</a><a class="ltx_ref" href="#e">2</a></p>'
                             '<div id="d"></div><div id="d"></div><div id="e"></div>')
    records = [equation("q", ["q"], [0]), equation("d", ["d"]), equation("e", ["e"])]
    first, second = resolve_links(source, "paper_v1.html", records, [{"id": "p"}], {"q", "d"})
    assert first["status"] == "duplicate_native_dom_id"
    assert second["status"] == "not_both_in_capped_inventory"


def test_reject_cross_document_urls():
    """Resolve links only within the known registered source version."""
    assert local_fragment("#S1.E1", "1234.56789_v2.html") == "S1.E1"
    assert local_fragment("https://arxiv.org/html/1234.56789v2#A%2EB", "1234.56789_v2.html") == "A.B"
    assert local_fragment("/html/1234.56789v1#A", "1234.56789_v2.html") is None
    assert local_fragment("https://example.org/html/1234.56789v2#A", "1234.56789_v2.html") is None


def test_exact_cross_format_math_with_unequal_ids():
    """Use structure to match differing IDs and reject equal IDs with differing math."""
    left = [equation("p-1", [], latex="x=y"), equation("p-2", [], latex="x^2")]
    right = [equation("p-1", [], latex="x^3"), equation("p-17", [], latex=r"x = \left(y\right)"),
             equation("p-19", [], latex="x = y")]
    hg, hs = structural_members(left, lambda x: canonicalize(x["latex"]))
    tg, ts = structural_members(right, lambda x: canonicalize(x["latex"]))
    pairs = unique_matches(hg, tg, hs, ts)
    assert [(a["eq_id"], b["eq_id"]) for a, b in pairs] == [("p-1", "p-19")]
    assert ts["p-1"]["status"] == "no_structural_counterpart"


def test_repeated_uncapped_occurrence_blocks_alignment():
    """Withhold a structure repeated on either side even before candidate capping."""
    h, hs = structural_members([equation("a", []), equation("b", [])], lambda x: canonicalize(x["latex"]))
    t, ts = structural_members([equation("c", [])], lambda x: canonicalize(x["latex"]))
    assert unique_matches(h, t, hs, ts) == []
    assert hs["a"]["status"] == ts["c"]["status"] == "ambiguous_repeated_math"
