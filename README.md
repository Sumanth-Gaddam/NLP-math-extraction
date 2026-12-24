# ASTRA

**Source-grounded extraction and retrieval for mathematical notation in research papers.**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)
[![MIT licence](https://img.shields.io/badge/Licence-MIT-2E8555)](LICENSE)
[![Tests 74 passed, 1 skipped](https://img.shields.io/badge/Tests-74%20passed%20%7C%201%20skipped-2E8555)](tests/)

ASTRA deterministically extracts displayed equations, symbols, paper-scoped symbol definitions, equation names and explanations from 50 arXiv papers. It links outputs to source spans, scores equation similarity, and prepares paired retrieval-augmented generation (RAG) evaluations. Extraction uses structural rules, source evidence and a pinned spaCy parser. No large language model performs extraction. The RAG evaluation uses a separate generation model.

```mermaid
flowchart LR
    A["Versioned arXiv snapshots"] --> B["Verified HTML and TeX"]
    B --> C["Display and symbol extraction"]
    B --> D["Source spans and dependency checks"]
    C --> E["Equation and symbol records"]
    D --> E
    E --> F["Equation similarity"]
    E --> G["Retrieval contexts"]
    G --> H["Paired RAG evaluation"]
```

## Results

The corpus counts were recomputed from the sealed dataset and its companion relation and RAG files. The sealed dataset SHA-256 is `7c5d397cf41403b47e515aa0fbf7429106b4c5d565af728581e19727d8eb35e3`. Development scores were checked against the v28 evidence and reproduced from the registered replay inputs.

| Measure | Verified result |
| --- | ---: |
| Papers | 50 |
| Equations | 839 |
| Distinct symbol keys | 1,552 |
| Distinct paper–symbol pairs | 2,448 |
| Published paper-scoped definitions | 463 (18.91% of pairs) |
| Symbol keys without a published meaning in any paper | 1,256 / 1,552 |
| Equation relation pairs | 100 |
| Recorded RAG runs | 16 |
| Definition precision on development cases | 76.85% |
| Definition recall on development cases | 28.52% |
| Definition F1 on development cases | 41.60% |

See the [methodology](docs/METHODOLOGY.md) for score definitions and the [experiment history](docs/EXPERIMENTS.md) for evidence and selection decisions.

## Quickstart

Run from the repository root with Python 3.12.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-model.txt

python -m scripts.fetch_papers --format html --format tex
python -m astra.pipeline_v28 --output outputs/source-run
python -m pytest -q -rs
```

Omit the format flags to fetch all three registered formats. Use `--paper 2205.13163 --format html` with the fetcher and `--paper 2205.13163` with the pipeline for a one-paper run. The fetcher waits at least three seconds between requests, including redirects. It checks SHA-256 before saving a file. If arXiv's rendering has changed, use a separately held copy of the exact snapshot with `--data-dir`. The output directory must be new.

The pipeline writes the dataset, provenance, similarity scores, paired RAG prompts and a run summary. On the full saved corpus the source-only path regenerated 839 equations, 1,552 symbol keys and 231 definitions, and produced 100 pair scores and 16 prompts. The historical replay uses separately held intermediate evidence and reproduces the v28 definition-selection candidate. See [architecture](docs/ARCHITECTURE.md) for its replay inputs and the distinction between the release pipeline, historical candidate and sealed snapshot.

Tests use synthetic fixtures by default. The integration test for a registered paper runs when its HTML is available. To generate RAG answers, install [the optional CUDA dependencies](requirements-rag.txt), supply a local Qwen2.5-7B-Instruct snapshot at the registered revision, and run `python -m scripts.run_v28_rag --help` for the one-condition runner.

## Limitations

- Definition recall is low. Conservative abstention leaves most paper–symbol pairs undefined, and reuse of a symbol within one paper can still produce ambiguity.
- The per-paper display cap and HTML rendering quality affect equation coverage. One registered paper lacks usable TeX. HTML can change when arXiv regenerates a rendering even for the same version.
- Definition development data informed policy selection. Strict lexical agreement and source traceability have limited ability to establish semantic correctness. Independent held-out superiority remains unestablished.
- Equation similarity measures agreement with a small reviewed pair set. The eight-question RAG study is exploratory and the availability of 16 recorded runs does not establish a general benefit from retrieval.

## Repository layout

| Path | Contents |
| --- | --- |
| [astra/](astra/) | Extraction, replay, similarity and retrieval |
| [scripts/](scripts/) | Paper fetcher and optional local RAG generation |
| [data/papers_manifest.csv](data/papers_manifest.csv) | Versions, licence labels and content hashes |
| [examples/equations.json](examples/equations.json) | Six attributed CC BY 4.0 output records |
| [config/](config/) | Registered pair IDs, scoring parameters and RAG questions |
| [tests/](tests/) | Extraction and release regression tests |
| [docs/](docs/) | Architecture, methodology and experiment history |

## AI assistance, licence and citation

AI tools assisted development, reviewing extraction candidates and assessing some relation and RAG results. The relation references include student-confirmed AI-assisted judgments. Codex assisted preparation and verification of this release.

The software uses the [MIT licence](LICENSE). Paper and example terms are described in [NOTICE](NOTICE). To cite the software, use **Venkata Sai Sumanth Gaddam. ASTRA, version 28 (2026).** [Citation metadata](CITATION.cff)
