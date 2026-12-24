"""Build paper-scoped retrieval contexts."""

import json

from . import rag


def retrieval_inputs(final, questions):
    """Reuse the frozen retrieval method and restrict meanings to included equations."""
    contexts, _ = rag.build_contexts(final, questions)
    paste_sheet = []
    for pid, row in contexts.items():
        ids = row["context_equation_ids"]
        visible = {(s, e.rsplit("-", 1)[0]) for e in ids for s in final["equations"][e]["symbols"]}
        context = row["context"]
        filtered = {s: {p: m for p, m in meanings.items() if (s, p) in visible}
                    for s, meanings in context["symbols"].items()}
        context["symbols"] = {s: meanings for s, meanings in filtered.items() if meanings}
        row["context_symbol_count"] = len(context["symbols"])
        text = json.dumps(context, ensure_ascii=False)
        row["context_chars"] = len(text)
        for condition, header in (("with_context", rag.WITH_CONTEXT_HEADER), ("no_context", rag.NO_CONTEXT_HEADER)):
            paste_sheet += [f"########## {pid} | {condition} | open a NEW chat ##########", header,
                            "", "QUESTION:", row["question"], ""]
            if condition == "with_context":
                paste_sheet += ["DATASET CONTEXT (JSON):", text, ""]
    return contexts, "\n".join(paste_sheet)
