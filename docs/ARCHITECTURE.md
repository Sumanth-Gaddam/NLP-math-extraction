# Architecture

ASTRA uses versioned arXiv HTML as the primary source. The manifest registers 50 HTML and PDF files and 49 assembled TeX files by SHA-256. The downloader accepts only the registered bytes. The release extractor reads HTML for displayed equations and uses verified TeX, when present, for additional definition evidence. PDF files are available for inspection and cross-format research.

| Stage | Implementation | Output |
| --- | --- | --- |
| Display extraction | v9 HTML row grouping, native IDs, quality-ranked cap of 25, document-order IDs | LaTeX, MathML and native locations |
| Symbol extraction | v11 structured notation with native MathML fallback | Written symbols associated with each equation |
| Names and explanations | v22 owned source spans from adjacent sentences and native equation references | A source-backed name or explanation where supported |
| Definitions | v11 candidate generation and publication rules, followed by v28 dependency verification on recovery candidates | Paper-scoped meanings and evidence locators |
| Relations | Archived v12 pair features and signed scoring rule | Scores for available registered pairs |
| Retrieval and generation | BM25 and targeted retrieval, same-paper context filtering, optional pinned-model runner | Paired prompts with and without context |

`python -m astra.pipeline_v28` runs the source-only path. It writes the resulting dataset, relations, prompts, provenance and run summary to a fresh output directory. Raw outputs can contain material from papers under several licences. Keep them local unless the applicable licence permits redistribution.

`python -m astra.replay_v28` verifies and replays the final historical definition-selection step. Its separately held inputs are a v23 baseline, archived v26 proposals, the HTML and TeX text corpora, and the development references. The input paths and hashes are registered in [replay_v28.py](../astra/replay_v28.py). The development references are loaded after the extraction decisions. The replay verifies the historical intermediate candidate hash before writing it. The sealed submission has its own checksum.

The source-only path reconstructs the equation and symbol inventory from the paper snapshots. It generates definitions directly from the available sources. The sealed dataset retains earlier verified definitions and archived naming decisions, so publication counts and text fields can differ.
