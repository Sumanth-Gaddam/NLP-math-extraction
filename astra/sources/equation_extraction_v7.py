"""Native HTML display grouping reused by the v8 and v9 extractors."""

import re
from bs4 import Tag

ROW_CLASS = "ltx_eqn_row"


CONTAINER = {"ltx_equation", "ltx_equationgroup"}


BLOCKED = {"ltx_bibliography", "ltx_biblist", "ltx_figure", "ltx_table", "ltx_caption"}


CONTINUATION = re.compile(r"^\s*(?:&?\s*)?(?:[=<>≤≥≠≈+−-]|\\(?:leq?|geq?|approx|times|cdot|pm|mp)\b)")


def container(node):
    """Recognize LaTeXML display wrappers independent of inline cell attributes."""
    return isinstance(node, Tag) and node.name != "tr" and bool(CONTAINER.intersection(node.get("class", ())))


def class_set(node):
    """Read a tag's HTML class list as a set."""
    return set(node.get("class", ()))


def html_partition(rows, mode):
    """Group container rows or partition independent, explicitly numbered rows."""
    if mode == "container":
        return [rows]
    groups, pending = [], []
    for row in rows:
        if pending and pending[-1]["labels"] and not CONTINUATION.search(row["latex"]):
            groups.append(pending)
            pending = []
        pending.append(row)
    if pending:
        groups.append(pending)
    return groups
