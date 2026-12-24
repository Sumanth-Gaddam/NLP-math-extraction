"""Run ASTRA's source-only release pipeline on verified arXiv snapshots."""

import argparse
from collections import defaultdict
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import spacy

from . import definition_spans_v11, equation_context_v22, equation_names_v22
from . import html_reference_v14, symbol_notation_v11
from ._io import digest, read_json, write_json
from .definitions_v28 import accept_candidate
from .downstream_v28 import paired_prompts, score_pairs
from .ownership_v26 import relation
from .papers import ROOT, load_manifest
from .sources import equation_extraction_v9 as extraction
from .symbol_notation_v11 import exact_literal

CONFIG = ROOT / "config/v28.json"


def verified_path(data, source, track):
    path = source.path(data, track)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run python -m scripts.fetch_papers.")
    if digest(path) != source.hashes[track]:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return path


def source_options(nlp, book, keys):
    """Generate definition options only for unambiguous equation symbols."""
    by_identity = defaultdict(list)
    for symbol in keys:
        by_identity[exact_literal(symbol) or symbol].append(symbol)
    identities = {key: values[0] for key, values in by_identity.items() if len(values) == 1}
    candidates = definition_spans_v11.source_candidates(
        nlp, book, set(identities), {key: keys[symbol] for key, symbol in identities.items()}
    )
    return {identities[key]: values for key, values in candidates.items()}


def checked_options(parse, book, symbol, options):
    """Apply the v28 ownership gate to source-only recovery candidates."""
    accepted = []
    for option in options:
        locator = option["locator"]
        paragraph = asdict(book.corpus.paragraphs[locator["paragraph_index"]])
        row = {
            "symbol": symbol,
            "meaning": option["phrase"],
            "placeholder_sentence": locator["placeholder_sentence"],
            "span_in_placeholder_sentence": locator["span_in_formula_placeholder_sentence"],
            "ownership_relation": relation({**option, "symbol": symbol})["relation"],
        }
        passed, _, _ = accept_candidate(parse, row, paragraph)
        if passed:
            accepted.append(option)
    return accepted


def extract_paper(data, source, nlp, parse):
    """Regenerate displays, notation and source evidence for one paper."""
    path = verified_path(data, source, "html")
    pid = source.arxiv_id
    book = extraction.select(extraction.html_paper(path, pid, source.hashes["html"], context=True), ranked=True)
    records = [asdict(record) for record in book.equations]
    context, _, _ = equation_context_v22.build_paper(
        path, [asdict(record) for record in book.uncapped_equations], records,
        [asdict(paragraph) for paragraph in book.corpus.paragraphs], html_reference_v14,
    )
    equations, evidence = {}, {}
    keys = defaultdict(set)
    for record in book.equations:
        item = context[record.eq_id]
        info, selected, _ = equation_context_v22.select(item["items"])
        equation_context_v22.verify_selected(item, selected, info)
        name, name_spans, _ = equation_names_v22.choose(None, item["items"])
        notation = symbol_notation_v11.read_equation(data.parent, "html", record, {"baseline": [], "selected": []}, set())
        for symbol in notation["selected"]:
            keys[symbol].update(index for index in record.context_paragraphs if index is not None)
        equations[record.eq_id] = {
            "equation": record.latex, "symbols": notation["selected"], "name": name, "info": info,
        }
        evidence[record.eq_id] = {
            "source": path.name, "sha256": source.hashes["html"], "location": item["location"],
            "paragraph_ids": {key: value["id"] for key, value in item["paragraphs"].items()},
            "info_spans": selected, "name_spans": name_spans,
        }

    definitions = {}
    html_options = source_options(nlp, book, keys)
    for symbol, options in html_options.items():
        if published := definition_spans_v11.source_publication(options, None, minimum=4):
            definitions[symbol] = ("html", published)
    unresolved = {symbol: pages for symbol, pages in keys.items() if symbol not in definitions}

    books = {"html": book}
    if unresolved and source.hashes["tex"] and source.path(data, "tex").is_file():
        tex_path = verified_path(data, source, "tex")
        books["tex"] = extraction.latex_paper(tex_path, pid, source.hashes["tex"])

    for track, candidate_book in books.items():
        if not unresolved:
            break
        options_by_symbol = html_options if track == "html" else source_options(
            nlp, candidate_book, {symbol: set() for symbol in unresolved},
        )
        for symbol in sorted(unresolved.keys() & options_by_symbol.keys()):
            options = checked_options(parse, candidate_book, symbol, options_by_symbol[symbol])
            if published := definition_spans_v11.source_publication(options, None, minimum=0):
                definitions[symbol] = (track, published)
        unresolved = {symbol: pages for symbol, pages in unresolved.items() if symbol not in definitions}

    return equations, keys, definitions, evidence, records


def run(data, output, paper_ids=()):
    papers = load_manifest()
    if unknown := set(paper_ids) - papers.keys():
        raise ValueError(f"Unknown paper IDs: {', '.join(sorted(unknown))}")
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    selected = [source for pid, source in papers.items() if not paper_ids or pid in paper_ids]
    config = read_json(CONFIG)
    spacy.util.fix_random_seed(config["seed"])
    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    parse = lru_cache(maxsize=4096)(nlp)
    equations, inventory, equation_evidence, meaning_evidence = {}, [], {}, {}
    symbols = defaultdict(lambda: {"papers": [], "meanings": []})

    for source in selected:
        rows, keys, definitions, evidence, records = extract_paper(data, source, nlp, parse)
        pid = source.arxiv_id
        for symbol in keys:
            symbols[symbol]["papers"].append(pid)
        for symbol, (track, definition) in definitions.items():
            symbols[symbol]["meanings"].append({"paper_id": pid, "meaning": definition["phrase"]})
            meaning_evidence.setdefault(symbol, []).append({
                "paper_id": pid, "source_track": track, "sha256": source.hashes[track],
                "source": source.path(data, track).name,
                "phrase": definition["phrase"], "rule": definition["rule"],
                "locator": definition["locator"],
            })
        equations.update(rows)
        inventory.extend(records)
        equation_evidence.update(evidence)
        print(f"{pid} · {len(rows)} displays", flush=True)

    dataset = {"equations": equations, "symbols": dict(sorted(symbols.items()))}
    relations, missing_pairs = score_pairs(dataset, inventory, config)
    prompts = paired_prompts(dataset, config["rag_questions"])
    output.mkdir(parents=True)
    for name, value in {
        "dataset.json": dataset, "relations.json": relations, "rag_prompts.json": {"runs": prompts},
        "provenance.json": {"equations": equation_evidence, "definitions": meaning_evidence},
        "run_summary.json": {"mode": "source_only", "paper_ids": [source.arxiv_id for source in selected],
                             "equations": len(equations), "symbols": len(symbols),
                             "definitions": sum(len(row["meanings"]) for row in symbols.values()),
                             "relation_pairs": len(relations), "missing_relation_pairs": missing_pairs,
                             "prepared_rag_prompts": len(prompts)},
    }.items():
        write_json(output / name, value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paper", action="append", default=[], help="Select an ID from the manifest. Repeat as needed.")
    args = parser.parse_args()
    try:
        run(args.data_dir, args.output, args.paper)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"ASTRA: {exc}\n")


if __name__ == "__main__":
    main()
