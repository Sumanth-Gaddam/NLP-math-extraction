"""Experimental structural boundaries for display math in assembled TeX."""
import re

TOKEN = re.compile(
    r"(?P<env>\\(?P<role>begin|end)\s*\{(?P<name>[^{}]+)\})"
    r"|(?P<command>\\(?:part|chapter|(?:sub)*section|(?:sub)?paragraph|caption|"
    r"item|maketitle|title|author|bibliography|printbibliography|par)(?![A-Za-z]))"
    r"|(?P<delim>\\[\[\]()]|\$\$?)|(?P<escaped>\\\\|\\\$)"
    r"|(?P<blank>\n[ \t]*\n)"
)
DISPLAY = re.compile(r"(?:equation|align|alignat|flalign|eqnarray|gather|multline|split|displaymath)\*?")
STRUCTURE = re.compile(r"(?:figure|table|tabular|tabularx|longtable|minipage|abstract|"
                       r"thebibliography|document|enumerate|itemize|description)\*?")
PROSE_START = re.compile(r"[A-Z][A-Za-z’'-]+(?:[ \t]+[A-Za-z’'-]+){2,}[ \t,.;:]")
CLOSER = {"$$": "$$", r"\[": r"\]"}


def bounded_displays(source, failures):
    """Yield closed displays and report discontinuities at document boundaries."""
    stack, inline = [], None

    def abandon(boundary, position):
        """Drop the ambiguous stack with an original source-line audit record."""
        if stack:
            name, opening = stack[0]
            failures.append({"line": source.count("\n", 0, opening.start()) + 1,
                             "boundary_line": source.count("\n", 0, position) + 1,
                             "environment": name, "reason": "display_crosses_document_boundary",
                             "boundary": boundary})
            stack.clear()

    for match in TOKEN.finditer(source):
        value, name, role = match[0], match["name"], match["role"]
        if match["command"] or (name and STRUCTURE.fullmatch(name)):
            abandon(value, match.start())
            inline = None
            continue
        if match["blank"]:
            if PROSE_START.match(source[match.end():].lstrip()):
                abandon("paragraph break followed by prose", match.start())
                inline = None
            continue
        if match["escaped"]:
            continue
        if inline:
            if value == inline:
                inline = None
            # A double dollar inside dollar-inline mode closes the first
            # inline expression and immediately opens the next.
            continue
        if role == "begin" and DISPLAY.fullmatch(name):
            if stack and name.rstrip("*") != "split":
                abandon(f"new display {name}", match.start())
            stack.append((name, match))
        elif stack and (role == "end" and name == stack[-1][0]
                        or value == CLOSER.get(stack[-1][0])):
            env, opening = stack.pop()
            if not stack:
                yield opening.start(), match.end(), opening.end(), match.start(), env
        elif not stack:
            if value in CLOSER:
                stack.append((value, match))
            elif value in ("$", r"\("):
                inline = "$" if value == "$" else r"\)"
    abandon("end of document", len(source))
