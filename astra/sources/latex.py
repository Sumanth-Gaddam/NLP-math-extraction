"""Extract and number displays from hash-verified assembled TeX, without executing TeX."""
import bisect
import re

from pylatexenc.latex2text import LatexNodes2Text

from ..equations import clean
from ..schema import EquationRecord, Paper, TextCorpus
from ._macros import MacroResolver, _read_delimited, _skip_space
from ._shared import CAP, exclusion, paragraph, presentation

DISPLAYS = ("equation|align|alignat|flalign|eqnarray|gather|multline|split|displaymath")
TOKEN = re.compile(r"\\(begin|end)\s*\{([^{}]+)\}|\\[\[\]]|(?<!\\)\$\$|\\\\")
INLINE = re.compile(r"\\\\|\\\$|(?<!\$)\$(?!\$)(?:\\.|[^$\\])+?\$|\\\((?:\\(?!\)).|[^\\])*?\\\)", re.S)
TAG = re.compile(r"\\(tag\*?|label|nonumber|notag)(?![A-Za-z])")
COMMENTS = re.compile(r"\\[^\n]|%[^\n]*\n?")
VERBATIM = re.compile(r"\\begin\{(verbatim\*?|lstlisting|minted|comment|Verbatim)\}.*?\\end\{\1\}", re.S)
REF = re.compile(r"\\(?:eqref|ref|autoref)\{([^{}]+)\}")
BREAK = re.compile(r"\n[ \t]*\n|\\par\b")
ROW = re.compile(r"\\(?:begin|end)\s*\{[^{}]+\}|\\\\\*?(?:\[[^\]]*\])?|\\[{}]|[{}]")

NUMBER_WITHIN = re.compile(r"\\numberwithin\s*\{equation\}\s*\{section\}")
NUMBER_EVENT = re.compile(
    r"\\(?:(section|appendix)(?![A-Za-z*])|(begin|end)\s*\{subequations\}|"
    r"(setcounter|addtocounter)\s*\{equation\}\s*\{(-?\d+)\})"
)
POSTFIX_PRIMES = re.compile(r"(?<=[A-Za-z0-9}\])])('+)")



def mask(value):
    """Preserve line and character offsets while hiding source content."""
    return re.sub(r"[^\n]", " ", value)


def prepare(raw):
    """Strip comments, mask definitions and retain offsets in assembled source.

    Returns
    -------
    tuple
        Scannable document body and source-ordered macro resolver.
    """
    source = VERBATIM.sub(lambda m: mask(m[0]), raw)
    source = COMMENTS.sub(lambda m: mask(m[0]) if m[0].startswith("%") else m[0], source)
    resolver = MacroResolver.from_source(source)
    parts = list(source)
    for definition in resolver.definitions:
        parts[definition.start:definition.end] = mask(source[definition.start:definition.end])
    source = "".join(parts)
    begin = re.search(r"\\begin\s*\{document\}", source)
    end = re.search(r"\\end\s*\{document\}", source)
    if begin:
        source = mask(source[:begin.end()]) + source[begin.end():]
    return source[:end.start()] if end else source, resolver


def displays(source):
    """Yield outer display spans, suppressing nested displays."""
    stack = []
    for m in TOKEN.finditer(source):
        if m[0] == r"\\":
            continue
        if m[1] == "begin" and re.fullmatch(r"(?:" + DISPLAYS + r")\*?", m[2]):
            stack.append((m[2], m))
        elif m[0] == r"\[" or (m[0] == "$$" and not stack):
            stack.append((m[0], m))
        elif stack and (m[1] == "end" and m[2] == stack[-1][0]
                        or m[0] == r"\]" and stack[-1][0] == r"\["
                        or m[0] == "$$" and stack[-1][0] == "$$"):
            env, opening = stack.pop()
            if not stack:
                yield opening.start(), m.end(), opening.end(), m.start(), env


def split_rows(value):
    """Split only at top-level row separators in a display body."""
    level = 0
    start = 0
    for m in ROW.finditer(value):
        if m[0] == "{" or m[0].startswith(r"\begin"):
            level += 1
        elif m[0] == "}" or m[0].startswith(r"\end"):
            level = max(0, level - 1)
        elif level == 0 and m[0].startswith(r"\\"):
            yield start, value[start:m.start()]
            start = m.end()
    if value[start:].strip():
        yield start, value[start:]


def row_metadata(row):
    """Read tags, author anchors and numbering directives out of a row."""
    labels, anchors, suppressed, end, chunks = [], [], False, 0, []
    for m in TAG.finditer(row):
        if m.start() < end:
            continue
        chunks.append(row[end:m.start()])
        end = m.end()
        if m[1] in ("notag", "nonumber"):
            suppressed = True
        else:
            val, stop, closed = _read_delimited(row, _skip_space(row, m.end()), "{", "}")
            if closed:
                end = stop
                (anchors if m[1] == "label" else labels).append(val)
    return "".join(chunks) + row[end:], labels, anchors, suppressed


def numbered_groups(body, env, counter, format_number=str):
    """Group unnumbered continuations and assign one counter per numbered row."""
    if env.startswith("alignat"):
        body = re.sub(r"^\s*\{\d+\}", "", body)
    separate = env.rstrip("*") in ("align", "alignat", "flalign", "gather", "eqnarray")
    auto = env in ("equation", "align", "alignat", "flalign", "gather", "eqnarray", "multline")
    pending, anchors = [], []
    numbered = []
    rows = list(split_rows(body)) if separate else [(0, body)]
    for _, row in rows:
        tex, labels, refs, suppressed = row_metadata(row)
        pending.append(tex.strip())
        anchors.extend(refs)
        if auto and not suppressed and not labels and tex.strip():
            counter += 1
            labels = [format_number(counter)]
        standalone_array_row = (env.rstrip("*") == "eqnarray" and bool(
            re.search(r"[^&\s]+\s*&\s*(?:[=<>]|\\(?:leq?|geq?|approx|equiv))", tex)))
        if labels or standalone_array_row:
            numbered.append((r" \\ ".join(pending), labels, anchors, counter))
            pending, anchors = [], []
    if pending and any(pending):
        numbered.append((r" \\ ".join(pending), [], anchors, counter))
    merged = []
    for tex, labels, anchors, position in numbered:
        if merged:
            prev, old_labels, old_anchors, _ = merged[-1]
            lead = re.sub(r"^\s*(?:&\s*)?", "", tex)
            previous_open = exclusion(prev) == "ends_with_operator_or_relation"
            continuation = (exclusion(tex) == "starts_with_relation_missing_lhs" or
                            lead.startswith(r"\left.") or
                            (re.match(r"[+\-]|\\(?:times|cdot|pm|mp)\b", lead)
                             and prev.rstrip()[-1:] not in ",.;"))
            if previous_open or continuation:
                merged[-1] = (prev + r" \\ " + tex, old_labels + labels, old_anchors + anchors, position)
                continue
        merged.append((tex, labels, anchors, position))
    yield from merged


def make_corpus(pid, source, spans, resolver):
    """Scan prose outside displays and retain inline annotations and TeX references."""
    corpus = TextCorpus(pid, [])
    locations = []
    starts = [0] + [e for _, e, *_ in spans]
    stops = [s for s, *_ in spans] + [len(source)]
    for start, stop in zip(starts, stops):
        cursor = start
        for match in [*BREAK.finditer(source, start, stop), None]:
            end = match.start() if match else stop
            chunk = source[cursor:end]
            formulas = []
            def placeholder(m):
                """Expand an inline math annotation without mixing it into prose."""
                if m[0] in (r"\\", r"\$"):
                    return m[0]
                opening = 2 if m[0].startswith(r"\(") else 1
                expanded = resolver.expand(m[0][opening:-opening], source_offset=cursor + m.start())
                formulas.append(clean(expanded.expanded))
                return f" ⟦{len(formulas) - 1}⟧ "
            text = INLINE.sub(placeholder, chunk)
            links = ["#" + key for key in REF.findall(text)]
            text = REF.sub(lambda m: "(" + m[1] + ")", text)
            try:
                text = LatexNodes2Text().latex_to_text(text)
            except (ValueError, IndexError, TypeError):
                # Splitting a TeX paragraph can leave a command argument incomplete.
                text = re.sub(r"\\[A-Za-z]+\*?|[{}]", "", text)
            if text.strip():
                i = len(corpus.paragraphs)
                key = f"line-{source.count(chr(10), 0, cursor) + 1}-{i + 1}"
                corpus.paragraphs.append(paragraph(key, text, formulas, links))
                corpus.reference_links[key] = links
                if i:
                    corpus.previous_paragraph[key] = i - 1
                locations.append(cursor)
            cursor = match.end() if match else end
    return corpus, locations


class EquationNumbers:
    """Track common section counters, appendix tags, and subequation groups."""

    def __init__(self, source, resolver):
        """Index numbering events in source order without executing TeX."""
        self.events = iter(NUMBER_EVENT.finditer(source))
        self.event = next(self.events, None)
        self.counter = self.section = 0
        self.reset = bool(NUMBER_WITHIN.search(source))
        self.appendix = False
        self.parent = None
        self.resolver = resolver
        self.offset = 0

    def advance(self, position):
        """Apply the numbering events before the next display."""
        self.offset = position
        while self.event and self.event.start() < position:
            name, sub, command, number = self.event.groups()
            self.event = next(self.events, None)
            if name == "section":
                self.section += 1
                if self.reset:
                    self.counter = 0
            elif name == "appendix":
                self.section = 0
                self.appendix = True
            elif sub == "begin":
                self.counter += 1
                self.parent = self.counter
                self.counter = 0
            elif sub == "end" and self.parent is not None:
                self.counter, self.parent = self.parent, None
            elif command == "addtocounter":
                self.counter += int(number)
            elif command == "setcounter":
                self.counter = int(number)

    def format(self, number):
        """Format a counter with source-literal numbering directives."""
        section = chr(64 + self.section) if self.appendix and 1 <= self.section <= 26 else str(self.section)
        base = self.parent if self.parent is not None else number
        explicit = self.resolver.expand(r"\theequation", source_offset=self.offset).expanded
        if re.fullmatch(r"(?:[A-Za-z.0-9 -]|\\thesection|\\arabic\s*\{equation\})+", explicit) and r"\arabic" in explicit:
            label = re.sub(r"\\arabic\s*\{equation\}", str(base), explicit.replace(r"\thesection", section))
        else:
            label = f"{section}.{base}" if self.reset else str(base)
        return label + chr(96 + number) if self.parent is not None and 1 <= number <= 26 else label


def standard_primes(tex):
    """Spell postfix prime marks as a grouped TeX superscript."""
    # Do not rewrite apostrophes inside any literal text or operator argument.
    text = re.compile(r"\\(?:text|textrm|textnormal|mathrm|mbox|operatorname)\s*\{")
    parts, end = [], 0
    for m in text.finditer(tex):
        if m.start() < end:
            continue
        _, stop, closed = _read_delimited(tex, m.end() - 1, "{", "}")
        if closed:
            parts.append(POSTFIX_PRIMES.sub(lambda p: "^{" + r"\prime" * len(p[0]) + "}", tex[end:m.start()]))
            parts.append(tex[m.start():stop])
            end = stop
    parts.append(POSTFIX_PRIMES.sub(lambda p: "^{" + r"\prime" * len(p[0]) + "}", tex[end:]))
    return "".join(parts)


def extract(path, paper_id, checksum, *, guard_boundaries=False, group_source=None):
    """Read selected TeX displays and paragraph-level evidence for one paper."""
    raw = path.read_bytes().decode("utf-8-sig", errors="replace")
    source, resolver = prepare(raw)
    records, failures = [], []
    if guard_boundaries:
        from .tex_boundaries_v2 import bounded_displays
        spans = list(bounded_displays(source, failures))
    else:
        spans = list(displays(source))
    corpus, locations = make_corpus(paper_id, source, spans, resolver)
    numbering = EquationNumbers(source, resolver)
    uncommented = COMMENTS.sub(lambda m: mask(m[0]) if m[0].startswith("%") else m[0], raw)
    numbering.reset = bool(NUMBER_WITHIN.search(uncommented))
    for start, end, first, last, env in spans:
        line = source.count("\n", 0, start) + 1
        gap = bisect.bisect_left(locations, start)
        ctx = [gap - 1 if gap else None, gap if gap < len(locations) else None]
        numbering.advance(start)
        body = source[first:last]
        groups = (group_source(body, env, numbering.counter, numbering.format, resolver, first)
                  if group_source else ((tex, labels, anchors, position, None) for tex, labels, anchors, position in
                                       numbered_groups(body, env, numbering.counter, numbering.format)))
        for tex, labels, anchors, position, source_expansion in groups:
            numbering.counter = position
            expanded = source_expansion or resolver.expand(tex, source_offset=start)
            latex = standard_primes(clean(tex if source_expansion else expanded.expanded))
            why = exclusion(latex)
            if why:
                failures.append({"line": line, "reason": why})
                continue
            markup = presentation(latex)
            n = len(records) + 1
            loc = {"file": path.name, "sha256": checksum, "start_line": line,
                   "end_line": source.count("\n", 0, end) + 1, "environment": env,
                   "unexpanded_latex": clean(tex),
                   "expanded_macros": sorted({call["macro"] for call in expanded.applied})}
            if source_expansion:
                loc["unexpanded_latex"] = clean(body)
            trail = {"extract_latex_display": f"{env} at source line {line}",
                     "expand_local_macros": f"{len(expanded.applied)} calls expanded",
                     "select_max_25_document_order": f"position {n}"}
            if n <= CAP and (expanded.warnings or expanded.unsupported):
                failures.append({"line": line, "reason": "macro_expansion",
                                 "details": expanded.warnings + expanded.unsupported})
            if n <= CAP and "<mrow" not in markup:
                failures.append({"line": line, "reason": "presentation_conversion"})
            records.append(EquationRecord(paper_id, f"{paper_id}-{n}", latex, "latex", loc,
                                          labels, ctx, [markup], [markup], anchors, anchors, trail))
    return Paper(records[:CAP], corpus, "ok" if records else "no_displays", failures, records)
