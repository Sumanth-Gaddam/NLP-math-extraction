"""Read and validate the paper inventory shared by fetching and extraction."""

import csv
from dataclasses import dataclass
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/papers_manifest.csv"
TRACKS = ("html", "pdf", "tex")


@dataclass(frozen=True)
class PaperSource:
    arxiv_id: str
    version: str
    hashes: dict[str, str]

    @property
    def versioned_id(self):
        return self.arxiv_id + self.version

    def path(self, data, track):
        stem = self.arxiv_id if track == "tex" else f"{self.arxiv_id}_{self.version}"
        return data / track / f"{stem}.{track}"


def load_manifest(path=MANIFEST):
    """Reject malformed or duplicate identifiers before using them in paths or URLs."""
    papers = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            pid, version = row["arxiv_id"], row["version"]
            if not re.fullmatch(r"[0-9]{4}\.[0-9]{4,5}", pid) or not re.fullmatch(r"v[1-9][0-9]*", version):
                raise ValueError(f"Invalid arXiv identifier or version on row {len(papers) + 2}")
            if pid in papers:
                raise ValueError(f"Duplicate arXiv identifier {pid}")
            hashes = {track: row[f"{track}_sha256"] for track in TRACKS}
            for track, checksum in hashes.items():
                if track == "tex" and checksum == "":
                    continue
                if not re.fullmatch(r"[0-9a-f]{64}", checksum):
                    raise ValueError(f"Invalid SHA-256 for {pid} {track}")
            papers[pid] = PaperSource(pid, version, hashes)
    if not papers:
        raise ValueError("No paper records in the manifest")
    return papers
