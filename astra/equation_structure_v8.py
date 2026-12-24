"""Scope-aware, conservative extension of the v7 equation comparator."""

from collections import defaultdict
from bisect import bisect_right
from functools import lru_cache
import re
import unicodedata

from . import equation_structure_v7 as v7
from .sources import latex
from .sources._macros import MacroResolver

CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
COMMAND = re.compile(r"\\([A-Za-z@]+)|\\.")
SCOPE = re.compile(r"\\(?:(begin|end)\s*\{([^{}]+)\}|(begingroup|endgroup)\b|[A-Za-z@]+|[^\n])|[{}]")
OPEN = {"(": ")", "[": "]", "{": "}", "⟨": "⟩"}
CLOSE = set(OPEN.values())
BOUNDARY = {v7.ROW, ("column_break",), ("alignment",)}
NAMED_LIMITS = {"min", "max", "argmin", "argmax", "inf", "sup", "lim", "liminf", "limsup"}
NORM_OPEN, NORM_CLOSE = ("fence", "open", "‖"), ("fence", "close", "‖")


def invalid_controls(text):
    """Return original offsets and code points for invalid C0/C1 controls."""
    return [{"offset": m.start(), "codepoint": f"U+{ord(m[0]):04X}"} for m in CONTROL.finditer(text)]


def symbol(value):
    """Read an ordinary atom without interpreting scripts or table nodes."""
    return value[1] if value and value[0] == "atom" else ""


def visible_fence(node):
    """Recover a fence glyph even when a script is attached to its closing atom."""
    return symbol(node[1] if node[0] == "script" else node)


def comma_wraps(nodes):
    """Find physical comma-breaks inside a delimiter pair that actually closes."""
    stack, wraps = [], set()
    for i, node in enumerate(nodes):
        tok = visible_fence(node)
        if tok in OPEN:
            stack.append((OPEN[tok], []))
        elif tok in CLOSE:
            if stack and tok == stack[-1][0]:
                wraps.update(stack.pop()[1])
            elif tok != "⟩":
                stack.clear()
        elif node == v7.ROW and stack and i and symbol(nodes[i-1]) == ",":
            stack[-1][1].append(i)
        elif node == ("column_break",):
            stack.clear()
    return wraps


def display_rows(nodes):
    """Remove proven tuple wraps before applying v7 equation row logic."""
    wraps = comma_wraps(nodes)
    rows = v7.row_runs(tuple(node for i, node in enumerate(nodes) if i not in wraps))
    # AMS may place sentence punctuation before \tag or after the last row,
    # whereas a transcription may finish each complete row with punctuation.
    return tuple(tuple(row) for row in rows)


class Parser(v7.Parser):
    """Recognize source operator syntax that needs context beyond token aliases."""

    def atom(self, token):
        """Keep explicit norm directions and admit scoped stack syntax."""
        if token in (r"\lVert", r"\rVert"):
            return [NORM_OPEN if token == r"\lVert" else NORM_CLOSE]
        if token == r"\atop":
            return [("atop",)]
        if token in (r"\argmin", r"\argmax"):
            return [("operator", token[1:])]
        return super().atom(token)

    def sequence(self, stop=None, env=None, grid=False):
        """Scope local font declarations to a group or the current alignment cell."""
        out, styled = [], []
        style = None

        def finish_style():
            """Materialize the contiguous declared scope before a boundary."""
            if styled:
                out.append(("style", style, tuple(styled)))
                styled.clear()

        while token := self.peek():
            if token == stop:
                finish_style()
                self.pop()
                if env is None or self.literal() == env:
                    return out
                raise ValueError("environment mismatch")
            if token.startswith("\\") and token[1:] in v7.STYLE_DECL:
                finish_style()
                style = v7.STYLE[v7.STYLE_DECL[self.pop()[1:]]]
                continue
            if grid and token in ("&", r"\\"):
                finish_style()
                style = None
            target = styled if style else out
            if token in {"^", "_", "'", "′", "″", "‴"}:
                if not target or target[-1] in BOUNDARY:
                    raise ValueError("script without base")
                target[-1] = self.scripts(target[-1])
                continue
            self.pop()
            if token != "&" or grid:
                target.extend(self.atom(token))
        if stop:
            raise ValueError(f"unclosed {env or stop}")
        finish_style()
        return out


def roman_word(nodes):
    """Recognize a plain alphabetic roman mathematical label."""
    if nodes and all(symbol(n).isascii() and symbol(n).isalpha() for n in nodes):
        return "".join(map(symbol, nodes))
    return ""


def normalized_styles(style, nodes):
    """Distribute explicit bold upright over individual glyphs and retain scope."""
    if style != "bold_upright":
        return (("style", style, nodes),)
    output = []
    for node in nodes:
        char = symbol(node)
        if char and (char.isalpha() or char.isdigit()):
            output.append(("style", style, (node,)))
        elif char in {",", ";", ".", "(", ")", "[", "]"}:
            output.append(node)
        elif node[0] == "style" and node[1] == style:
            output.append(node)
        else:
            output.append(("style", style, (node,)))
    return tuple(output)


def meaningful_group(nodes):
    """Retain group boundaries enclosing a row, layout pair or unbalanced fence."""
    if any(n in BOUNDARY or n == ("atop",) for n in nodes):
        return True
    stack = []
    for node in nodes:
        ch = visible_fence(node)
        if ch in OPEN:
            stack.append(OPEN[ch])
        elif ch in CLOSE:
            if not stack or stack.pop() != ch:
                return True
    return bool(stack)


def script_base(node):
    """Keep compound script bases intact even if their outer group is redundant."""
    if node[0] == "group":
        return v7.grouped(normalize(node[1]))
    normalized = normalize((node,), script_atom=True)
    return v7.grouped(normalized)


def operator_stack(arg, base):
    """Normalize a two-line atop stack only as a named operator's lower limit."""
    if base[0] == "operator" and base[1] in NAMED_LIMITS and arg.count(("atop",)) == 1:
        i = arg.index(("atop",))
        if i and 0 < i < len(arg) - 1:
            return (("substack", (arg[:i], arg[i+1:])),)
    return arg


def normalize(nodes, *, label=False, script_atom=False):
    """Normalize TeX wrappers while preserving math roles and attachment."""
    out = []
    for node in nodes:
        kind = node[0]
        if kind == "group":
            children = normalize(node[1], label=label)
            out.extend((v7.grouped(children),) if children and (script_atom or meaningful_group(children)) else children)
        elif kind == "script":
            _, base, sub, sup = node
            base = script_base(base)
            sub, sup = normalize(sub, label=True), normalize(sup, label=True)
            out.append(("script", base, operator_stack(sub, base), sup))
        elif kind == "style":
            _, style, raw = node
            children = normalize(raw)
            word = roman_word(children) if label and style == "roman" else ""
            if len(word) >= 2:
                out.append(("roman_label", word))
            elif script_atom:
                out.append(("style", style, children))
            else:
                out.extend(normalized_styles(style, children))
        elif kind == "text" and label and re.fullmatch(r"[A-Za-z]{2,}", node[1]):
            out.append(("roman_label", node[1]))
        elif kind in {"frac", "root", "binomial"}:
            out.append((kind, normalize(node[1]), normalize(node[2])))
        elif kind == "accent":
            out.append((kind, node[1], normalize(node[2])))
        elif kind == "grid":
            out.append((kind, node[1], tuple(tuple(normalize(cell) for cell in row) for row in node[2])))
        elif kind == "substack":
            out.append((kind, tuple(normalize(row) for row in node[1])))
        elif kind == "mathop":
            arg = normalize(node[1][0])
            word = roman_word(arg[0][2]) if len(arg) == 1 and arg[0][:2] == ("style", "roman") else ""
            out.append(("operator", word) if len(word) >= 2 else (kind, (arg,)))
        elif kind == "underset":
            lower, base = (normalize(value) for value in node[1])
            if len(base) == 1 and base[0][0] == "operator":
                out.append(("script", base[0], operator_stack(lower, base[0]), ()))
            else:
                out.append((kind, (lower, base)))
        else:
            out.append(node)
        if len(out) >= 2 and out[-2] == ("operator", "arg"):
            last = out[-1]
            base = last[1] if last[0] == "script" else last
            if base in (("operator", "min"), ("operator", "max")):
                new = ("operator", "arg" + base[1])
                out[-2:] = [("script", new, *last[2:]) if last[0] == "script" else new]
    # Explicit directional norms and ordinary paired double bars share a glyph,
    # but directional singles, Bra/Ket bars and unpaired bars keep their roles.
    norm_indices = [i for i, node in enumerate(out) if node in {NORM_OPEN, NORM_CLOSE, ("atom", "‖")}
                    or (node[0] == "script" and node[1] in {NORM_CLOSE, ("atom", "‖")})]
    for a, b in zip(norm_indices[::2], norm_indices[1::2]):
        first, end = out[a], out[b]
        closing = end[1] if end[0] == "script" else end
        if first == NORM_CLOSE or closing == NORM_OPEN or a + 1 == b or any(n in BOUNDARY for n in out[a+1:b]):
            continue
        out[a] = NORM_OPEN
        out[b] = ("script", NORM_CLOSE, *end[2:]) if end[0] == "script" else NORM_CLOSE
    return tuple(out)


@lru_cache(maxsize=8192)
def canonicalize(text):
    """Build a strict structure or abstain on invalid serialization."""
    if marks := invalid_controls(text):
        return v7.Structure((), error="invalid control " + ", ".join(sorted({m["codepoint"] for m in marks})))
    value = text.strip()
    for fence in ("$$", "$"):
        if value.startswith(fence) and value.endswith(fence) and len(value) > len(fence) * 2:
            value = value[len(fence):-len(fence)]
            break
    parser = Parser(value)
    try:
        nodes = normalize(parser.sequence())
        if parser.fence_depth:
            raise ValueError("unclosed left fence")
        return v7.Structure(display_rows(nodes), tuple(parser.tags), tuple(sorted(parser.unknown)))
    except (ValueError, RecursionError, IndexError, TypeError) as error:
        return v7.Structure((), tuple(parser.tags), tuple(sorted(parser.unknown)), str(error))


class AuthorComparer:
    """Apply unambiguous definitions to free references and native TeX scopes."""

    def __init__(self, path):
        """Index all source definitions and retain their original ordering."""
        self.raw = path.read_text(encoding="utf-8-sig", errors="replace") if path.is_file() else ""
        self.lines = self.raw.splitlines(keepends=True)
        _, self.resolver = latex.prepare(self.raw)
        commented = latex.VERBATIM.sub(lambda m: latex.mask(m[0]), self.raw)
        commented = latex.COMMENTS.sub(lambda m: latex.mask(m[0]) if m[0].startswith("%") else m[0], commented)
        source = list(commented)
        for definition in self.resolver.definitions:
            source[definition.start:definition.end] = latex.mask(commented[definition.start:definition.end])
        self.scope_positions, self.scope_values = [-1], [()]
        active = []
        for token in SCOPE.finditer("".join(source)):
            marker = ("env", token[2]) if token[1] else ("brace", "") if token[0] in "{}" else ("group", "")
            if token[1] == "begin" or token[0] == "{" or token[3] == "begingroup":
                active.append((marker, token.start()))
            elif token[1] == "end" or token[0] == "}" or token[3] == "endgroup":
                if active and active[-1][0] == marker:
                    active.pop()
            else:
                continue
            self.scope_positions.append(token.end())
            self.scope_values.append(tuple(active))
        self.definition_scopes = {d.start: () if d.command == "gdef" else self.scope_at(d.start)
                                  for d in self.resolver.definitions}
        starts = defaultdict(set)
        for d in self.resolver.definitions:
            starts[d.name].add((d.replacement, d.argument_count, d.optional_default))
        self.ambiguous = {name for name, assignments in starts.items() if len(assignments) > 1}
        doc = re.search(r"\\begin\s*\{document\}", self.raw)
        self.preamble = MacroResolver([d for d in self.resolver.definitions if doc and d.start < doc.start()
                                       and d.name not in self.ambiguous and not self.definition_scopes[d.start]])

    def scope_at(self, offset):
        """Return the enclosing lexical scope without executing the document."""
        return self.scope_values[bisect_right(self.scope_positions, offset) - 1]

    def __call__(self, text, *, native_line=None):
        """Expand eligible author macros even when the built-in parser knows them."""
        if invalid_controls(text):
            return canonicalize(text)
        named = {m[1] for m in COMMAND.finditer(text) if m[1]}
        if native_line is None:
            ambiguous = named & self.ambiguous
            if ambiguous:
                return v7.Structure((), unknown=tuple("\\" + name for name in sorted(ambiguous)),
                                    error="ambiguous source definition without a source line")
            resolver, offset = self.preamble, None
        else:
            offset = sum(map(len, self.lines[:native_line - 1]))
            scope = self.scope_at(offset)
            resolver = MacroResolver([d for d in self.resolver.definitions if d.start <= offset and
                                      scope[:len(self.definition_scopes[d.start])] == self.definition_scopes[d.start]])
        expanded = resolver.expand(text, source_offset=offset)
        if expanded.unsupported or expanded.warnings:
            return v7.Structure((), error="unresolved source macro: " + ", ".join(expanded.unsupported + expanded.warnings))
        if native_line is None:
            ambiguous = {m[1] for m in COMMAND.finditer(expanded.expanded) if m[1]} & self.ambiguous
            if ambiguous:
                return v7.Structure((), unknown=tuple("\\" + name for name in sorted(ambiguous)),
                                    error="ambiguous source macro dependency")
        return canonicalize(expanded.expanded)
