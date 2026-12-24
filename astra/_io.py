"""Read and write ASTRA's archived inputs and generated artefacts."""
import csv
import json
from hashlib import file_digest
from pathlib import Path

SEED = 120


def read_json(path: Path) -> dict:
    """Read an archived JSON object in UTF-8, allowing a byte order mark.

    Parameters
    ----------
    path : Path
        JSON file to read.

    Returns
    -------
    dict
        Decoded JSON object.
    """
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: dict, *, newline: str = "\n") -> None:
    """Write UTF-8 JSON with the archive's indentation and line endings.

    Parameters
    ----------
    path : Path
        Destination file.
    value : dict
        Records in their intended publication order.
    newline : str, optional
        Line ending convention for this artefact.
    """
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8", newline=newline)


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    """Write a review table as UTF-8 CSV with a byte order mark.

    Parameters
    ----------
    path : Path
        Destination file.
    header : list of str
        Column labels.
    rows : list of list
        Review records in presentation order.
    """
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def digest(path):
    """Fingerprint a local artifact without materializing its bytes."""
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()
