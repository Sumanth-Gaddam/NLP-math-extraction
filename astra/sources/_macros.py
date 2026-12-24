"""Deterministic, bounded expansion of common author-defined math macros."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Iterable


@dataclass(frozen=True, slots=True)
class MacroDefinition:
    """One source-ordered macro definition."""

    name: str
    replacement: str
    argument_count: int
    optional_default: str | None
    command: str
    start: int
    end: int
    line: int


@dataclass(slots=True)
class ExpansionResult:
    """Expanded representation with complete non-fatal diagnostics."""

    original: str
    expanded: str
    applied: list[dict[str, object]] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        """Serialize the result to plain JSON-compatible values."""
        return asdict(self)


def _skip_space(text: str, pos: int) -> int:
    """Advance over whitespace."""
    while pos < len(text) and text[pos].isspace():
        pos += 1
    return pos


def _read_command(text: str, pos: int) -> tuple[str | None, int]:
    """Read a TeX control sequence starting at *pos*."""
    if pos >= len(text) or text[pos] != "\\":
        return None, pos
    match = re.match(r"\\([A-Za-z@]+|.)", text[pos:])
    if not match:
        return None, pos + 1
    return match.group(1), pos + match.end()


def _read_delimited(text: str, pos: int, opener: str, closer: str) -> tuple[str, int, bool]:
    """Read a balanced delimited value without executing TeX."""
    if pos >= len(text) or text[pos] != opener:
        return "", pos, False
    depth = 0
    cursor = pos
    while cursor < len(text):
        char = text[cursor]
        if char == "%" and (cursor == 0 or text[cursor - 1] != "\\"):
            newline = text.find("\n", cursor)
            cursor = len(text) if newline < 0 else newline + 1
            continue
        if char == "\\":
            _, cursor = _read_command(text, cursor)
            continue
        if char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return text[pos + 1 : cursor], cursor + 1, True
        cursor += 1
    return text[pos + 1 :], len(text), False


def _read_argument(text: str, pos: int) -> tuple[str | None, int, bool]:
    """Read one mandatory TeX argument, including an unbraced atom."""
    pos = _skip_space(text, pos)
    if pos >= len(text):
        return None, pos, False
    if text[pos] == "{":
        value, end, closed = _read_delimited(text, pos, "{", "}")
        return value, end, closed
    if text[pos] == "\\":
        _, end = _read_command(text, pos)
        return text[pos:end], end, True
    return text[pos], pos + 1, True


def parse_macro_definitions(source: str) -> list[MacroDefinition]:
    """Parse supported ``newcommand``/``renewcommand``/``def`` definitions.

    Definitions are retained in source order so expansion can respect the
    equation's source position.  Unsupported parameter texts are omitted rather
    than guessed.
    """
    definitions: list[MacroDefinition] = []
    pattern = re.compile(r"\\(newcommand|renewcommand|providecommand|def|gdef|DeclareMathOperator)\b")
    for match in pattern.finditer(source):
        command = match.group(1)
        pos = _skip_space(source, match.end())
        if command in {"def", "gdef"}:
            name, pos = _read_command(source, pos)
            if not name:
                continue
            parameter_start = pos
            while pos < len(source) and source[pos] != "{":
                if source[pos] == "\n" and pos - parameter_start > 200:
                    break
                pos += 1
            parameter_text = source[parameter_start:pos]
            if re.sub(r"#\d|\s", "", parameter_text):
                continue
            replacement, end, closed = _read_delimited(source, pos, "{", "}")
            if not closed:
                continue
            numbers = [int(value) for value in re.findall(r"#(\d)", parameter_text)]
            argument_count = max(numbers, default=0)
            definitions.append(
                MacroDefinition(
                    name=name,
                    replacement=replacement,
                    argument_count=argument_count,
                    optional_default=None,
                    command=command,
                    start=match.start(),
                    end=end,
                    line=source.count("\n", 0, match.start()) + 1,
                )
            )
            continue

        if pos < len(source) and source[pos] == "*":
            pos = _skip_space(source, pos + 1)
        if pos < len(source) and source[pos] == "{":
            raw_name, pos, closed = _read_delimited(source, pos, "{", "}")
            if not closed:
                continue
            name_match = re.fullmatch(r"\s*\\([A-Za-z@]+)\s*", raw_name)
            name = name_match.group(1) if name_match else None
        else:
            name, pos = _read_command(source, pos)
        if not name:
            continue
        pos = _skip_space(source, pos)
        argument_count = 0
        optional_default: str | None = None
        if pos < len(source) and source[pos] == "[":
            raw_count, pos, closed = _read_delimited(source, pos, "[", "]")
            if not closed or not raw_count.strip().isdigit():
                continue
            argument_count = int(raw_count.strip())
            pos = _skip_space(source, pos)
            if pos < len(source) and source[pos] == "[":
                optional_default, pos, closed = _read_delimited(source, pos, "[", "]")
                if not closed:
                    continue
        pos = _skip_space(source, pos)
        replacement, end, closed = _read_delimited(source, pos, "{", "}")
        if not closed:
            continue
        if command == "DeclareMathOperator":
            replacement = r"\operatorname{" + replacement + "}"
        definitions.append(
            MacroDefinition(
                name=name,
                replacement=replacement,
                argument_count=argument_count,
                optional_default=optional_default,
                command=command,
                start=match.start(),
                end=end,
                line=source.count("\n", 0, match.start()) + 1,
            )
        )
    return definitions


class MacroResolver:
    """Expand supported macros with recursion, cycle, and depth guards."""

    def __init__(self, definitions: Iterable[MacroDefinition], max_depth: int = 20) -> None:
        """Create a resolver from source-ordered definitions."""
        self.definitions = tuple(sorted(definitions, key=lambda item: item.start))
        self.max_depth = max_depth

    @classmethod
    def from_source(cls, source: str, max_depth: int = 20) -> "MacroResolver":
        """Construct a resolver by parsing definitions from *source*."""
        return cls(parse_macro_definitions(source), max_depth=max_depth)

    def _active(self, source_offset: int | None) -> dict[str, MacroDefinition]:
        """Return last-definition-wins macros active at *source_offset*."""
        active: dict[str, MacroDefinition] = {}
        for definition in self.definitions:
            if source_offset is not None and definition.start > source_offset:
                break
            active[definition.name] = definition
        return active

    def expand(self, text: str, *, source_offset: int | None = None) -> ExpansionResult:
        """Expand supported macro calls in *text* without executing TeX."""
        result = ExpansionResult(original=text, expanded=text)
        active = self._active(source_offset)
        result.expanded = self._expand_text(text, active, result, depth=0, stack=())
        result.unsupported = list(dict.fromkeys(result.unsupported))
        result.warnings = list(dict.fromkeys(result.warnings))
        return result

    def _expand_text(
        self,
        text: str,
        active: dict[str, MacroDefinition],
        result: ExpansionResult,
        *,
        depth: int,
        stack: tuple[str, ...],
    ) -> str:
        """Recursively expand a text fragment using only active definitions."""
        if depth > self.max_depth:
            result.warnings.append(f"macro_expansion_depth_exceeded:{self.max_depth}")
            return text
        output: list[str] = []
        pos = 0
        while pos < len(text):
            if text[pos] != "\\":
                output.append(text[pos])
                pos += 1
                continue
            name, command_end = _read_command(text, pos)
            definition = active.get(name or "")
            if definition is None:
                output.append(text[pos:command_end])
                pos = command_end
                continue
            if definition.name in stack:
                result.warnings.append(
                    "macro_cycle:" + "->".join(stack + (definition.name,))
                )
                output.append(text[pos:command_end])
                pos = command_end
                continue

            cursor = command_end
            arguments: list[str] = []
            if definition.optional_default is not None:
                cursor = _skip_space(text, cursor)
                if cursor < len(text) and text[cursor] == "[":
                    value, cursor, closed = _read_delimited(text, cursor, "[", "]")
                    if not closed:
                        result.warnings.append(f"unclosed_optional_argument:{definition.name}")
                    arguments.append(value)
                else:
                    arguments.append(definition.optional_default)
            while len(arguments) < definition.argument_count:
                value, next_cursor, closed = _read_argument(text, cursor)
                if value is None:
                    result.unsupported.append(f"missing_argument:{definition.name}")
                    break
                arguments.append(value)
                cursor = next_cursor
                if not closed:
                    result.warnings.append(f"unclosed_argument:{definition.name}")
            if len(arguments) < definition.argument_count:
                output.append(text[pos:command_end])
                pos = command_end
                continue

            replacement = definition.replacement
            for index, argument in enumerate(arguments, start=1):
                replacement = replacement.replace(f"#{index}", argument)
            expanded = self._expand_text(
                replacement,
                active,
                result,
                depth=depth + 1,
                stack=stack + (definition.name,),
            )
            if re.search(r"\\[A-Za-z@]+$", expanded) and text[cursor:cursor + 1].isalpha():
                expanded += " "
            output.append(expanded)
            result.applied.append(
                {
                    "macro": f"\\{definition.name}",
                    "definition_line": definition.line,
                    "original_call": text[pos:cursor],
                    "expanded": expanded,
                }
            )
            pos = cursor
        return "".join(output)
