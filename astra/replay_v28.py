"""Replay v28 definition selection using separately held, hash-registered evidence."""

import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import spacy

from ._io import digest, read_json, write_json
from .definitions_v28 import accept_candidate
from .meaning_features_v3 import strict_match

# Historical paths are relative to the root of the private evidence workspace.
ARTIFACTS = {
    "baseline": ("experiments/final_hybrid_v23/dataset_12.json",
                 "16978c45058aa65d2336fb53dd449f731cf5de9eafd0a252bc093e2044a1b68d"),
    "additions": ("v28_implementation/dependencies/results_rerun/NEW_DEFINITION_PROVENANCE.json",
                  "b3d36053a40d98c77555d6b2531cc05bd1d963fde87cdce8844e36b8ffaaa408"),
    "references": ("STEP41E_NORMALIZED_EVIDENCE.json",
                   "814015d57a004a02316cde46b457af89d30943dad5f42e39873582fd1ade0789"),
    "html": ("experiments/equations_v9/full_corpus/html/text_corpus.json",
             "c006628190e363f9199b6cfd192ed40052b00f5e7bf3484c0d5ea6a5ce03b12b"),
    "latex": ("experiments/equations_v9/full_corpus/latex/text_corpus.json",
              "d7dffc156b7c326782feacd26c38330d666b14a96fa25172871147e06cf6a67f"),
}
CANDIDATE_SHA256 = "ac908611d66d3faf8de50039cde8726596a3ad00911c8db3db6115f858138d35"


def read_artifact(root, name):
    relative, expected = ARTIFACTS[name]
    path = root / relative
    if digest(path) != expected:
        raise ValueError(f"Unregistered replay input: {relative}")
    return read_json(path)


def definition_metrics(predictions, references):
    """Use the archived strict lexical match and NONE accounting."""
    counts = Counter(dict.fromkeys(("answerable", "none", "published", "strict", "partial", "none_published"), 0))
    for case in references:
        answerable = case["label"] == "ANSWERABLE"
        counts["answerable" if answerable else "none"] += 1
        prediction = predictions.get((case["paper_id"], case["symbol"]))
        if prediction:
            counts["published"] += 1
            if answerable:
                credit = strict_match(prediction, case["gold_meaning"])
                counts["strict"] += credit == 1
                counts["partial"] += credit == .5
            else:
                counts["none_published"] += 1
    return {
        **counts,
        "precision": counts["strict"] / counts["published"],
        "recall": counts["strict"] / counts["answerable"],
        "f1": 2 * counts["strict"] / (counts["published"] + counts["answerable"]),
    }


def replay(root):
    dataset = read_artifact(root, "baseline")
    candidates = read_artifact(root, "additions")
    corpora = {track: read_artifact(root, track) for track in ("html", "latex")}
    baseline = {(m["paper_id"], symbol): m["meaning"] for symbol, row in dataset["symbols"].items()
                for m in row["meanings"]}
    predictions = baseline.copy()
    owners = {(eid.rsplit("-", 1)[0], symbol) for eid, row in dataset["equations"].items()
              for symbol in row["symbols"]}
    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    parse = lru_cache(maxsize=4096)(nlp)
    decisions = Counter()
    for row in candidates:
        pid, symbol = row["paper_id"], row["symbol"]
        paragraph = corpora[row["track"]][pid]["paragraphs"][row["paragraph_index"]]
        start, end = row["source_span"]
        if paragraph["id"] != row["paragraph_id"] or paragraph["text"][start:end] != row["source_text"]:
            raise ValueError(f"Source span drift for {pid} / {symbol}")
        accepted, reason, _ = accept_candidate(parse, row, paragraph)
        decisions[reason] += 1
        if accepted:
            if (pid, symbol) in predictions or (pid, symbol) not in owners:
                raise ValueError(f"Invalid candidate owner {pid} / {symbol}")
            predictions[pid, symbol] = row["meaning"]
            dataset["symbols"][symbol]["meanings"].append({"paper_id": pid, "meaning": row["meaning"]})
    raw = json.dumps(dataset, ensure_ascii=False, indent=2).encode()
    if sha256(raw).hexdigest() != CANDIDATE_SHA256:
        raise ValueError("Replayed dataset differs from the registered v28 candidate")
    references = read_artifact(root, "references")
    return raw, {
        "candidate_sha256": CANDIDATE_SHA256, "examined": len(candidates),
        "accepted": len(predictions) - len(baseline), "reasons": dict(decisions),
        "baseline": definition_metrics(baseline, references),
        "experimental": definition_metrics(predictions, references),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError(f"Output directory already exists: {args.output}")
        raw, metrics = replay(args.evidence_root)
        args.output.mkdir(parents=True)
        (args.output / "candidate.json").write_bytes(raw)
        write_json(args.output / "definition_metrics.json", metrics)
        print(f"Verified v28 candidate SHA-256 {CANDIDATE_SHA256}")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"ASTRA replay: {exc}\n")


if __name__ == "__main__":
    main()
