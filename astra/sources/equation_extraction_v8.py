"""Loss-accounted native LaTeXML display extraction using v7 numbered rows."""

from hashlib import sha256

from bs4 import BeautifulSoup

from ..equations import clean
from ..equation_structure_v7 import STYLE_DECL, TOKEN
from ..equation_structure_v8 import canonicalize, invalid_controls
from ..schema import EquationRecord, Paper, TextCorpus
from ._shared import CAP, exclusion
from . import equation_extraction_v7 as v7


def source_rows(owner):
    """Enumerate explicit display rows and recover MathML outside their coverage."""
    if owner.name == "math":
        return [(owner, None)]
    explicit = [row for row in owner.select(f".{v7.ROW_CLASS}") if not row.find_parent(class_=v7.ROW_CLASS)]
    if not explicit:
        return [(owner, owner)]
    return [(row, row.find_parent(v7.container)) for row in explicit]


def native_cells(row, owner):
    """Capture original MathML cells, including cells whose annotation is missing."""
    candidates = [row] if row.name == "math" else row.find_all("math")
    return [math for math in candidates if math.find_parent(v7.container) is owner and
            not math.find_parent("math") and (row is owner or math is row or
            math.find_parent(class_=v7.ROW_CLASS) is row)]


def digest(text):
    """Hash a native source fragment at its serialization boundary."""
    return sha256(text.encode("utf-8")).hexdigest()


def tex_cell(math):
    """Keep a source cell's font declaration from leaking into its neighbor."""
    node = math.find("annotation", attrs={"encoding": "application/x-tex"})
    tex = clean((node.get_text().strip() if node else "") or math.get("alttext", ""))
    depth, loose_style = 0, False
    for token in TOKEN.findall(tex):
        depth += (token == "{") - (token == "}")
        if depth == 0 and token.startswith("\\") and token[1:] in STYLE_DECL:
            loose_style = True
    if loose_style and depth == 0 and canonicalize(tex).key:
        return "{" + tex + "}", True
    return tex, False


def display_owners(soup):
    """Return native display containers in document order."""
    return [n for n in soup.select(".ltx_equationgroup, .ltx_equation, math[display=block]")
            if not n.find_parent(lambda p: bool(v7.BLOCKED & v7.class_set(p)))
            and not n.find_parent(v7.container) and (v7.container(n) or n.name == "math")
            and not n.find_parent("math")]


def extract_html(path, pid, checksum, *, partition=None):
    """Record every discovered row and quarantine containers with lost math."""
    soup = BeautifulSoup(path.read_bytes(), "lxml")
    owners = display_owners(soup)
    equations, accounting = [], []
    for index, owner in enumerate(owners, 1):
        audit = {"container_order": index, "container_id": owner.get("id"), "html_file": path.name,
                 "html_sha256": checksum, "reason": "source_row_accounting", "rows": []}
        parsed, seen = [], set()
        for ordinal, (row, nearest) in enumerate(source_rows(owner), 1):
            cells = native_cells(row, nearest)
            seen.update(map(id, cells))
            fragments = [str(m) for m in cells]
            cell_tex = [tex_cell(m) for m in cells]
            is_empty = not cells and not row.get_text(strip=True)
            tags = row.select(".ltx_tag_equation")
            is_tag_only = not cells and bool(tags) and row.get_text(strip=True) == "".join(
                tag.get_text(strip=True) for tag in tags)
            serializable = bool(cell_tex) and all(tex and not invalid_controls(tex) for tex, _ in cell_tex)
            status = ("serialized" if serializable else "layout_only" if is_empty or is_tag_only
                      else "serialization_failed")
            evidence = {"row_order": ordinal, "row_id": row.get("id"), "status": status,
                        "math_ids": [m.get("id") for m in cells], "mathml_sha256": [digest(f) for f in fragments]}
            if status == "serialization_failed":
                evidence.update(mathml=fragments, source_text=row.get_text(" ", strip=True))
            if status == "serialized":
                labels = [tag.get_text(" ", strip=True).strip("()") for tag in tags
                          if tag.find_parent(class_=v7.ROW_CLASS) is row or row is nearest]
                math = {"latex": " ".join(value for value, _ in cell_tex), "labels": list(dict.fromkeys(labels)),
                        "math": fragments, "row_id": row.get("id"),
                        "anchors": list(dict.fromkeys(m.get("id") for m in cells if m.get("id")))}
                if any(scoped for _, scoped in cell_tex):
                    evidence["scoped_font_cell_ids"] = [m.get("id") for m, (_, scoped) in zip(cells, cell_tex, strict=True)
                                                        if scoped]
                parsed.append((math, evidence))
            audit["rows"].append(evidence)
        orphan = [m for m in owner.find_all("math") if id(m) not in seen and not m.find_parent("math")]
        if orphan:
            audit["unassigned_mathml"] = [{"id": m.get("id"), "mathml": str(m), "sha256": digest(str(m))}
                                           for m in orphan]
        if orphan or any(row["status"] == "serialization_failed" for row in audit["rows"]):
            audit["decision"] = "quarantined_incomplete_container"
            for _, row in parsed:
                row["status"] = "withheld_complete_row"
        elif not parsed:
            audit["decision"] = "layout_only_container"
        else:
            audit["decision"] = "numbered_rows"
            pooled = {id(material): row for material, row in parsed}
            material = [item for item, _ in parsed]
            groups = partition(material) if partition else v7.html_partition(material, "numbered")
            for group in groups:
                tex = r" \\ ".join(row["latex"] for row in group)
                evidence = [pooled[id(row)] for row in group]
                if (reason := exclusion(tex)):
                    for row in evidence:
                        row.update(status="excluded_group", exclusion=reason)
                    continue
                labels = list(dict.fromkeys(l for row in group for l in row["labels"] if l))
                if not labels and len(groups) == 1:
                    labels = list(dict.fromkeys(s.get_text(" ", strip=True).strip("()") for s in
                                               owner.select(".ltx_tag_equation, .ltx_tag_equationgroup")
                                               if s.get_text(strip=True)))
                fragments = [f for row in group for f in row["math"]]
                anchors = [key for row in group for key in row["anchors"]]
                loc = {"html_file": path.name, "html_sha256": checksum, "container_id": owner.get("id"),
                       "container_order": index, "html_rows": [row["row_id"] for row in group],
                       "source_row_orders": [r["row_order"] for r in evidence], "math_ids": anchors,
                       "display_detection": "standalone_block_math" if owner.name == "math" else "latexml_container"}
                eid = f"{pid}-{len(equations)+1}"
                trail = {"detect_html_display": loc["display_detection"],
                         "retain_source_mathml_cells": f"{len(fragments)} cells in {len(group)} rows",
                         "account_for_source_rows": f"container {index} has {len(audit['rows'])} accounted rows",
                         "select_max_25_document_order": f"position {len(equations)+1}"}
                equations.append(EquationRecord(pid, eid, tex, "html", loc, labels, [None, None],
                                                fragments, fragments, anchors, anchors, trail))
                for row in evidence:
                    row.update(status="published" if len(equations) <= CAP else "uncapped_only", equation_id=eid)
        accounting.append(audit)
    return Paper(equations[:CAP], TextCorpus(pid, []), "ok" if equations else "no_displays", accounting, equations)
