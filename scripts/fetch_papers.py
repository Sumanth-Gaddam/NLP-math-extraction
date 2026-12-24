"""Fetch the registered arXiv versions and install only verified paper files."""

import argparse
import gzip
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
import tarfile
from tempfile import NamedTemporaryFile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from astra._io import digest
from astra.papers import ROOT, TRACKS, load_manifest
from astra.tex_project import assemble_virtual_project

MAX_BYTES = 100_000_000
ORIGIN = "https://arxiv.org"
ENDPOINT = {"html": "html", "pdf": "pdf", "tex": "src"}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Fetcher:
    """Apply the request interval to downloads and redirects alike."""

    def __init__(self):
        self.opener = build_opener(NoRedirect())
        self.last_request = None

    def fetch(self, versioned_id, track):
        allowed = {f"/{ENDPOINT[track]}/{versioned_id}"}
        if track == "pdf":
            allowed.add(f"/pdf/{versioned_id}.pdf")
        if track == "tex":
            allowed.add(f"/e-print/{versioned_id}")
        url = f"{ORIGIN}/{ENDPOINT[track]}/{versioned_id}"
        for _ in range(4):
            parsed = urlsplit(url)
            if (parsed.scheme != "https" or parsed.netloc not in {"arxiv.org", "export.arxiv.org"}
                    or parsed.path not in allowed or parsed.query or parsed.fragment):
                raise ValueError(f"Redirect did not preserve the requested arXiv version ({versioned_id})")
            if self.last_request is not None:
                time.sleep(max(0, 3 - (time.monotonic() - self.last_request)))
            self.last_request = time.monotonic()
            request = Request(url, headers={"User-Agent": "ASTRA/28 (registered research corpus)"})
            try:
                with self.opener.open(request, timeout=60) as response:
                    raw = response.read(MAX_BYTES + 1)
                    if len(raw) > MAX_BYTES:
                        raise ValueError("Download exceeds the input size limit")
                    return raw
            except HTTPError as exc:
                with exc:
                    location = exc.headers.get("Location")
                    if exc.code not in {301, 302, 303, 307, 308} or not location:
                        raise
                    url = urljoin(url, location)
        raise ValueError("Too many redirects for the versioned source")


def tex_candidates(raw):
    """Yield plausible source representations without extracting a tarball to disk."""
    yield raw
    if raw.startswith(b"\x1f\x8b"):
        with gzip.GzipFile(fileobj=BytesIO(raw)) as stream:
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("Decompressed source exceeds the input size limit")
        yield raw
    try:
        archive = tarfile.open(fileobj=BytesIO(raw), mode="r:")
    except tarfile.ReadError:
        yield raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n").encode()
        return
    with archive:
        files = {}
        for member in archive:
            path = PurePosixPath(member.name)
            if (not member.isfile() or path.suffix.lower() != ".tex"
                    or path.is_absolute() or ".." in path.parts):
                continue
            with archive.extractfile(member) as stream:
                text = stream.read().decode("utf-8-sig", errors="replace")
            name = path.as_posix()
            if name in files:
                raise ValueError("Duplicate TeX archive entry")
            files[name] = text.replace("\r\n", "\n").replace("\r", "\n")
        if files:
            assembled, _ = assemble_virtual_project(dict(sorted(files.items())))
            yield assembled.encode()
            for text in files.values():
                yield text.encode()


def save_verified(path, raw, expected, track):
    candidates = tex_candidates(raw) if track == "tex" else (raw,)
    for content in candidates:
        if sha256(content).hexdigest() != expected:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(content)
                stream.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        return
    raise ValueError(f"SHA-256 mismatch (expected {expected}, downloaded {sha256(raw).hexdigest()})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--paper", action="append", help="Unversioned ID from the manifest. Repeat to select papers.")
    parser.add_argument("--format", choices=TRACKS, action="append", help="Repeat to select formats. Defaults to all.")
    args = parser.parse_args()
    papers = load_manifest()
    if args.paper and (unknown := set(args.paper) - papers.keys()):
        parser.error(f"Paper IDs missing from the manifest: {', '.join(sorted(unknown))}")

    fetcher = Fetcher()
    failures = 0
    for pid, paper in papers.items():
        if args.paper and pid not in args.paper:
            continue
        for track in dict.fromkeys(args.format or TRACKS):
            path = paper.path(args.data_dir, track)
            label = f"{paper.versioned_id} {track.upper()}"
            expected = paper.hashes[track]
            if not expected:
                print(f"{label} unavailable in the registered corpus")
                continue
            try:
                if path.exists():
                    if digest(path) != expected:
                        raise ValueError("Existing file has a different SHA-256. Move it before fetching.")
                    print(f"{label} verified locally")
                    continue
                save_verified(path, fetcher.fetch(paper.versioned_id, track), expected, track)
                print(f"{label} downloaded and verified")
            except (OSError, EOFError, URLError, ValueError, tarfile.TarError) as exc:
                failures += 1
                print(f"{label} failed: {exc}")
                if isinstance(exc, URLError) and not isinstance(exc, HTTPError):
                    raise SystemExit("Unable to reach arXiv. Check connectivity before continuing.") from None
                if getattr(exc, "code", None) in {403, 429, 503}:
                    raise SystemExit("arXiv refused or throttled requests. Try again later.") from None
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
