"""Assemble the historical TeX representation from a virtual project."""

from pathlib import PurePosixPath as Path
import re
from typing import Mapping


def _resolve_include_name(current: str, raw_name: str, files: Mapping[str, str]) -> str | None:
    """Resolve one input/include path against a virtual project mapping."""
    name = raw_name.strip().replace("\\", "/")
    if not name.endswith(".tex"):
        name += ".tex"
    parent = str(Path(current).parent).replace("\\", "/")
    candidates = [f"{parent}/{name}" if parent not in ("", ".") else name, name]
    candidates.extend(path for path in files if path.endswith("/" + name) or path == name)
    return next((candidate for candidate in candidates if candidate in files), None)


def assemble_virtual_project(files: Mapping[str, str]) -> tuple[str, tuple[str, ...]]:
    """Choose a root document and recursively inline local TeX includes."""
    if not files:
        raise ValueError("virtual project is empty")
    roots = [
        name for name, text in files.items()
        if "\\documentclass" in text and "\\begin{document}" in text
    ]
    if not roots:
        roots = [name for name, text in files.items() if "\\begin{document}" in text]
    if not roots:
        # Component-only source sets are still useful: concatenate TeX files in
        # stable order without inventing a document preamble.
        roots = sorted(name for name in files if name.lower().endswith(".tex"))[:1]
    warnings: list[str] = []

    def expand(name: str, stack: tuple[str, ...]) -> str:
        """Recursively inline one virtual file with cycle/missing guards."""
        if name in stack:
            warnings.append("include_cycle:" + "->".join(stack + (name,)))
            return f"% include cycle omitted: {name}\n"
        source = files[name]
        pattern = re.compile(r"\\(?:input|include)\s*\{([^{}]+)\}")

        def replace(match: re.Match[str]) -> str:
            """Replace one include command with resolved source content."""
            target = _resolve_include_name(name, match.group(1), files)
            if target is None:
                warnings.append(f"missing_include:{name}:{match.group(1)}")
                return match.group(0)
            return f"\n% BEGIN INCLUDED {target}\n{expand(target, stack + (name,))}\n% END INCLUDED {target}\n"

        return pattern.sub(replace, source)

    expanded = [(root, expand(root, ())) for root in roots]
    # Prefer the root yielding the most display evidence, then larger content.
    root, assembled = max(
        expanded,
        key=lambda item: (
            sum(item[1].count(marker) for marker in ("\\begin{equation", "\\begin{align", "\\[", "$$")),
            len(item[1]),
            item[0],
        ),
    )
    warnings.append(f"assembled_root:{root}")
    return assembled, tuple(dict.fromkeys(warnings))
