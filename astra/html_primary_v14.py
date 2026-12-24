"""Validate retrieval contexts against the extraction dataset."""


def valid_context(context, data):
    """Check that every sent formula and definition is a literal projection."""
    if context is None:
        return True
    for eid, value in context["equations"].items():
        if eid not in data["equations"] or any(data["equations"][eid].get(k) != v for k, v in value.items()):
            return False
    for symbol, values in context["symbols"].items():
        if symbol not in data["symbols"]:
            return False
        actual = {m["paper_id"]: m["meaning"] for m in data["symbols"][symbol]["meanings"]}
        if any(actual.get(p) != v for p, v in values.items()):
            return False
    return True
