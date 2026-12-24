"""Retrieve dataset contexts and run paired local RAG experiments."""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict


TOP_K, MAX_CONTEXT_CHARS = 4, 7000

STOP = set("""a an the of in on to for from with by at as is are be been was were this that these those which
where when while and or not we our it its their there here then than such can may will would also using use
used given let denote denotes defined define each all any some into over under between via what which does
do did how why who whom whose equation equations dataset paper papers explain mean means meaning symbol
symbols state states describe""".split())
WITH_CONTEXT_HEADER = (
    "You are assisting a scientist. Answer the question using ONLY the dataset context below (JSON "
    "extracted from arXiv papers). Cite equation IDs (e.g. 2007.11849-2) for every claim. If the context "
    "does not contain the information, say explicitly that it is not in the context.")
NO_CONTEXT_HEADER = "You are assisting a scientist. Answer the question. If you are not sure, say so explicitly."


GOLD = {   # question-derived gold ids for retrieval evaluation (see report); [] = correct answer is abstention
    "Bellman optimality equation": ["2007.11849-9"],
    "Darcy": ["2105.13136-18"],
    "2003.10973-20 and 2003.10973-21": ["2003.10973-20", "2003.10973-21"],
    "evidence lower bound": ["2407.06797-3", "2107.12329-1"],
    "density operator (master equations)": ["2508.14183-16"],
    "2203.14265-1 and 2203.14265-2": ["2203.14265-1", "2203.14265-2"],
    "1909.00787-5": ["1909.00787-5"],
    "GPU hours": [],
}

SYMBOL_WORDS = {"epsilon": r"\\epsilon|\\varepsilon", "alpha": r"\\alpha", "beta": r"\\beta", "gamma": r"\\gamma",
                "lambda": r"\\lambda", "theta": r"\\theta", "sigma": r"\\sigma", "rho": r"\\rho", "kappa": r"\\kappa"}
DENSITY_Q = re.compile(r"density (?:operator|matrix)|master equation|time evolution|lindblad", re.I)

DENSITY_EQ = re.compile(r"\\dot\{?\s*\\(?:rho|varrho)|\\frac\{\s*(?:\\mathrm\{d\}|d)\s*\\(?:rho|varrho)|"
                        r"\\partial_\{?t\}?\s*\\(?:rho|varrho)|\\mathcal\{L\}\s*\[\s*\\(?:rho|varrho)")


def words(text: str) -> list[str]:
    """Lower-case content words (LaTeX between $...$ removed).

    Parameters
    ----------
    text : str
        Free text.

    Returns
    -------
    list of str
        Tokens of three or more letters that are not stop words.
    """
    text = re.sub(r"\$[^$]*\$", " ", text or "")
    tokens = [w for w in re.findall(r"[a-z][a-z\-']{2,}", text.lower()) if w not in STOP]
    return tokens + [a + b for a, b in zip(tokens, tokens[1:])]


def bm25_index(docs: dict[str, list[str]], k1: float = 1.2, b: float = 0.75):
    """BM25 scorer over tokenised documents.

    Parameters
    ----------
    docs : dict
        Document id -> tokens.
    k1, b : float
        BM25 parameters (standard defaults).

    Returns
    -------
    callable
        score(query_tokens) -> dict id -> score.
    """
    n = len(docs)
    avg = sum(len(t) for _, t in sorted(docs.items())) / max(1, n)
    df = Counter(w for _, tokens in sorted(docs.items()) for w in sorted(set(tokens)))
    tfs = {k: Counter(t) for k, t in sorted(docs.items())}
    lens = {k: len(t) for k, t in sorted(docs.items())}

    def score(q: list[str]) -> dict[str, float]:
        """Score each document for the supplied tokens.

        Parameters
        ----------
        q : list of str
            Tokenized query, including adjacent compounds.

        Returns
        -------
        dict
            Positive BM25 scores keyed by equation ID.
        """
        out = {}
        for k, tf in sorted(tfs.items()):
            sc = 0.0
            for w in sorted(set(q)):
                if w in tf:
                    idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                    sc += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * lens[k] / avg))
            if sc > 0:
                out[k] = sc
        return out
    return score


def retrieve(question: str, equations: dict, symbols_of: dict, score, k: int) -> tuple[list[str], dict, str]:
    """Rank equation contexts using BM25 and question-specific rules.

    Parameters
    ----------
    question : str
        Question from the prompt sheet.
    equations : dict
        Final equations by ID.
    symbols_of : dict
        Symbol lists by equation ID.
    score : callable
        BM25 scoring function.
    k : int
        Maximum number of equations to return.

    Returns
    -------
    tuple
        Ranked equation IDs, rounded scores and a description of the retrieval route.
    """
    named = [e for e in re.findall(r"\d{4}\.\d{4,5}-\d+", question) if e in equations]
    papers = set(re.findall(r"\b(\d{4}\.\d{4,5})\b(?!-)", question))
    if papers and not any(e.rsplit("-", 1)[0] in papers for e in sorted(equations)):
        return [], {}, f"paper {sorted(papers)} not in dataset: empty context (tests abstention)"
    if named and not papers:
        papers = {e.rsplit("-", 1)[0] for e in named}
    scores = score(words(question))
    acr = [a.rstrip("s") for a in re.findall(r"\b[A-Z]{2,6}s?\b", question)
           if a.rstrip("s") not in {"GPU", "CPU", "ID", "IDS"}]
    if acr:
        for eid, record in sorted(equations.items()):
            text = f"{record.get('name') or ''} {record.get('info') or ''}"
            if any(re.search(rf"\b{re.escape(a)}s?\b", text) for a in acr):
                scores[eid] = scores.get(eid, 0.0) + 3.0
    multiple_papers = bool(re.search(r"\bpapers\b", question, re.I))
    rank_limit = 3 * k if multiple_papers else k
    for word, pat in sorted(SYMBOL_WORDS.items()):
        if re.search(rf"\b{word}\b", question, re.I):
            for e, syms in sorted(symbols_of.items()):
                if any(re.match(pat, s) for s in syms):
                    scores[e] = scores.get(e, 0.0) + 1.0
    for tok in re.findall(r"\b([A-Za-z])\^\*", question):
        for e, syms in sorted(symbols_of.items()):
            if any(re.fullmatch(rf"{tok}\^\{{?\*\}}?|{tok}\^\{{\\ast\}}", s) for s in syms):
                scores[e] = scores.get(e, 0.0) + 2.0
    boosted = set()
    if DENSITY_Q.search(question):
        for e, r in sorted(equations.items()):
            if DENSITY_EQ.search(r["equation"]):
                scores[e] = scores.get(e, 0.0) + 6.0
                boosted.add(e)
    pool = {e: v for e, v in sorted(scores.items()) if not papers or e.rsplit("-", 1)[0] in papers}
    best = max((pool[e] for e in sorted(pool)), default=0.0)
    pool = {e: v for e, v in sorted(pool.items()) if v >= 0.35 * best or e in boosted}
    ranked = list(named)
    for e in sorted(pool, key=lambda x: (-pool[x], x)):
        if len(ranked) >= rank_limit:
            break
        if e not in ranked:
            ranked.append(e)
    route = (("named equation ids first; " if named else "") + ("restricted to paper; " if papers else "")
             + "BM25 over name/info/meanings + symbol/maths boosts; relative cut 0.35; no fillers")
    ranked = ranked[:rank_limit]
    if multiple_papers:
        diversified, per_paper = [], Counter()
        for eid in ranked:
            paper = eid.rsplit("-", 1)[0]
            if per_paper[paper] < 2:
                diversified.append(eid)
                per_paper[paper] += 1
            if len(diversified) >= k:
                break
        ranked = diversified
        route += "; max 2 equations per paper"
    return ranked, {e: round(pool.get(e, 1.0), 4) for e in ranked}, route


def build_contexts(final: dict, questions: list[tuple[str, str]]) -> tuple[dict, str]:
    """Retrieve context and build the paired prompt sheet.

    Parameters
    ----------
    final : dict
        Final equation and symbol dataset.
    questions : list of tuple
        Prompt ID and question text in experiment order.

    Returns
    -------
    tuple of dict and str
        Context records and the rendered prompt sheet.
    """
    equations = final["equations"]
    meanings_by_paper = defaultdict(dict)
    for sym, r in sorted(final["symbols"].items()):
        for m in r["meanings"]:
            meanings_by_paper[m["paper_id"]][sym] = m["meaning"]
    docs = {e: words(" ".join([r["name"] or "", r["name"] or "", r["info"] or ""] +
                              [meanings_by_paper[e.rsplit("-", 1)[0]].get(s, "") for s in r["symbols"]]))
            for e, r in sorted(equations.items())}
    score = bm25_index(docs)
    symbols_of = {e: r["symbols"] for e, r in sorted(equations.items())}
    contexts, sheet, run = {}, [], 0
    for pid, question in questions:
        ranked, scores, route = retrieve(question, equations, symbols_of, score, TOP_K)
        ctx = {"equations": {}, "symbols": {}}
        for e in ranked:
            r = equations[e]
            ctx["equations"][e] = {"equation": r["equation"], "name": r["name"], "info": r["info"]}
            paper = e.rsplit("-", 1)[0]
            for s in r["symbols"]:
                meaning = meanings_by_paper[paper].get(s)
                if meaning:
                    ctx["symbols"].setdefault(s, {})[paper] = meaning
        text = json.dumps(ctx, ensure_ascii=False)
        included = ranked[:]
        while len(text) > MAX_CONTEXT_CHARS and len(ctx["equations"]) > 1:
            ctx["equations"].pop(included.pop())
            text = json.dumps(ctx, ensure_ascii=False)
        contexts[pid] = {"question": question, "retrieval": route,
                         "top_k": TOP_K, "retrieved": scores, "context_equation_ids": included,
                         "context_symbol_count": len(ctx["symbols"]), "context_chars": len(text),
                         "dataset_parts_used": "equations (equation, name, info) of the listed ids; symbol "
                                               "meanings of their symbols from the same papers",
                         "context": ctx}
        for cond in ("with_context", "no_context"):
            run += 1
            sheet.append(f"########## RUN {run:02d} | {pid} | {cond} | open a NEW chat ##########")
            sheet.append(WITH_CONTEXT_HEADER if cond == "with_context" else NO_CONTEXT_HEADER)
            sheet.append("")
            sheet.append("QUESTION:")
            sheet.append(question)
            if cond == "with_context":
                sheet.append("")
                sheet.append("DATASET CONTEXT (JSON):")
                sheet.append(text)
            sheet.append("")
    return contexts, "\n".join(sheet)
