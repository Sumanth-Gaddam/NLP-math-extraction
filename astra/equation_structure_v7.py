"""Conservative structural keys for mathematical displays and parser diagnostics."""

from dataclasses import dataclass
from functools import lru_cache
import re
import unicodedata

from latex2mathml.symbols_parser import convert_symbol

TOKEN = re.compile(r"\\[A-Za-z@]+|\\[^\n]|%[^\n]*|[^\s]")
WRAPPER = {"equation", "displaymath", "align", "aligned", "split", "gather", "gathered",
           "multline", "flalign", "alignat", "alignedat", "eqnarray"}
GRID_FENCES = {"matrix": (), "pmatrix": ("(", ")"), "bmatrix": ("[", "]"),
               "Bmatrix": ("{", "}"), "vmatrix": ("|", "|"), "Vmatrix": ("‖", "‖")}
GRID = set(GRID_FENCES) | {"array", "cases", "smallmatrix"}
DROP = set(r"\quad \qquad \enspace \thinspace \medspace \thickspace \! \, \; \: \> ~ \displaystyle \textstyle \scriptstyle \scriptscriptstyle \notag \nonumber \allowbreak \limits \nolimits".split()) | {r"\ "}
SIZING = re.compile(r"\\(?:left|right|middle|[bB]ig(?:g)?[lrm]?)$")
STYLE = {"mathbf": "bold_upright", "boldsymbol": "bold_math", "bm": "bold_math",
         "mathbfit": "bold_italic", "mathrm": "roman", "mathit": "italic", "mathtt": "monospace",
         "mathsf": "sans", "mathbb": "blackboard", "mathcal": "calligraphic", "mathscr": "script",
         "mathfrak": "fraktur", "mathnormal": "normal_math"}
STYLE_DECL = {"bf": "mathbf", "rm": "mathrm", "cal": "mathcal", "it": "mathit", "tt": "mathtt", "sf": "mathsf"}
TEXT = {"text", "mbox", "textrm", "textnormal", "textit", "textbf", "texttt", "textsf", "emph"}
OPERATORS = set("arg min max inf sup lim liminf limsup sin cos tan cot arcsin arccos arctan sinh cosh tanh ln log exp det dim gcd ker hom deg Pr mod bmod pmod injlim projlim".split())
ACCENT = {key: key for key in "hat tilde bar overline underline vec dot ddot dddot check breve acute grave mathring overrightarrow overleftarrow overleftrightarrow widecheck overbrace underbrace".split()}
ACCENT.update(widehat="hat", widetilde="tilde")
OTHER_ARITY = {"binom": 2, "overset": 2, "underset": 2, "stackrel": 2, "cancel": 1,
               "boxed": 1, "mathop": 1, "mathbin": 1, "mathrel": 1, "mathord": 1,
               "mathopen": 1, "mathclose": 1, "phantom": 1, "vphantom": 1, "hphantom": 1,
               "substack": 1, "kern": 0}
ALIASES = {"\\lvert": "|", "\\rvert": "|", "\\vert": "|", "\\lVert": "‖",
           "\\rVert": "‖", "\\Vert": "‖", r"\|": "‖", "\\mid": "|", r"\{": "{", r"\}": "}",
           r"\_": "_", r"\%": "%", r"\#": "#", r"\&": "&", r"\$": "$",
           "\\lbrace": "{", "\\rbrace": "}", "\\prime": "′", "−": "-", "∗": "*"}
RELATIONAL = frozenset("=<>≤≥≠≈≡∼≃∝∈∉⊂⊆⊃⊇")
INFIX = RELATIONAL | frozenset("+-×·*/")
PUNCT = frozenset(".,;")
ROW = ("row_break",)


@dataclass(frozen=True)
class Structure:
    """Canonical ordered rows plus parse coverage and discovered equation tags."""

    rows: tuple
    tags: tuple = ()
    unknown: tuple = ()
    error: str | None = None

    @property
    def key(self):
        """Return a comparison key only for understood complete expressions."""
        if self.error or self.unknown or not self.rows:
            return None
        first, last = self.rows[0][0], self.rows[-1][-1]
        if (first[0] == "atom" and first[1] in RELATIONAL or
                last[0] == "atom" and last[1] in INFIX or
                all(atom in {("atom", "…"), ("atom", "⋯"), ("atom", "⋮"), ("atom", ".")}
                    for row in self.rows for atom in row)):
            return None
        return self.rows


@lru_cache(maxsize=2048)
def glyph(token):
    """Normalize documented aliases without discarding Unicode math style."""
    if token in ALIASES:
        return ("atom", ALIASES[token])
    if token.startswith("\\"):
        code = convert_symbol(token)
        if code is None:
            return None
        value = chr(int(code, 16))
        return ("atom", ALIASES.get(value, value))
    name = unicodedata.name(token, "")
    if name.startswith("MATHEMATICAL ") and unicodedata.normalize("NFKC", token) != token:
        rest = name.removeprefix("MATHEMATICAL ")
        style = re.split(r" (?:CAPITAL|SMALL|DIGIT|NABLA|PARTIAL)", rest, maxsplit=1)[0].lower()
        match = {"bold": "bold_upright", "bold italic": "bold_italic", "double-struck": "blackboard",
                 "sans-serif": "sans", "monospace": "monospace", "italic": "italic",
                 "script": "script", "fraktur": "fraktur"}.get(style, style)
        return ("style", match, (("atom", unicodedata.normalize("NFKC", token)),))
    return ("atom", token)


def grouped(nodes):
    """Remove redundant singleton groups while retaining compound TeX atoms."""
    if len(nodes) == 1:
        return nodes[0]
    return ("group", tuple(nodes))


def row_runs(nodes, *, final_punctuation=True):
    """Derive display rows, joining only recognizable mathematical continuations."""
    output, line = [], []
    for value in (*nodes, ROW):
        if value != ROW:
            line.append(value)
            continue
        if not line:
            continue
        first = line[0][1] if line[0][0] == "atom" else ""
        previous = output[-1][-1] if output else None
        continuation = (first in RELATIONAL or (previous and previous[0] == "atom" and previous[1] in INFIX)
                        or (first in {"+", "-"} and not any(
                            node[0] == "atom" and node[1] in RELATIONAL for node in line)))
        if output and continuation and (not previous or previous not in {("atom", ","), ("atom", ";")}):
            output[-1].extend(line)
        else:
            output.append(line)
        line = []
    if final_punctuation and output:
        tail = output[-1]
        if len(tail) > 1 and tail[-1][0] == "atom" and tail[-1][1] in PUNCT:
            tail.pop()
    return tuple(tuple(row) for row in output)


def alignment_rows(nodes):
    """Keep the boundary between two independent alignment pairs on one row."""
    rows, cells, content = [], [], []
    for node in (*nodes, ROW):
        if node not in {ROW, ("alignment",)}:
            content.append(node)
            continue
        cells.append(content)
        content = []
        if node != ROW:
            continue
        complete = False
        for i, cell in enumerate(cells):
            following = cells[i + 1] if i + 1 < len(cells) else []
            next_is_relation = bool(following and following[0][0] == "atom" and following[0][1] in RELATIONAL)
            if complete and cell and next_is_relation and not (cell[0][0] == "atom" and cell[0][1] in RELATIONAL):
                rows.append(("column_break",))
                complete = False
            rows.extend(cell)
            complete = complete or any(atom[0] == "atom" and atom[1] in RELATIONAL for atom in cell)
        rows.append(ROW)
        cells = []
    return rows[:-1]


class Parser:
    """Walk a TeX token stream with explicit scopes for scripts and arrays."""

    def __init__(self, value):
        """Keep token offsets for retaining significant literal text."""
        self.value = value
        self.tokens = [m for m in TOKEN.finditer(value) if not m[0].startswith("%")]
        self.i = 0
        self.tags = []
        self.unknown = set()
        self.fence_depth = 0

    def peek(self):
        """Read the next token without consuming it."""
        return self.tokens[self.i][0] if self.i < len(self.tokens) else ""

    def pop(self):
        """Consume exactly one lexical token."""
        value = self.peek()
        if not value:
            raise ValueError("unexpected end")
        self.i += 1
        return value

    def literal(self, opener="{", closer="}"):
        """Read a balanced literal argument using original source spans."""
        if self.peek() != opener:
            raise ValueError(f"expected {opener}")
        self.pop()
        start = self.tokens[self.i - 1].end()
        depth = 1
        while depth:
            value = self.pop()
            depth += (value == opener) - (value == closer)
        return self.value[start:self.tokens[self.i - 1].start()]

    def argument(self):
        """Return one mathematical argument without consuming adjacent scripts."""
        if self.peek() == "{":
            self.pop()
            value = tuple(self.sequence("}"))
            while len(value) == 1 and value[0][0] == "group":
                value = value[0][1]
            return value
        nodes = self.atom(self.pop())
        if not nodes or nodes == [ROW]:
            raise ValueError("missing math argument")
        return tuple(nodes)

    def atom(self, token):
        """Parse one atom or a presentation control into ordered structural nodes."""
        if token in DROP:
            return []
        if token == "{":
            body = self.sequence("}")
            return [grouped(body)] if body else []
        if token in ("}", r"\end", r"\]", r"\)", "_", "^"):
            raise ValueError(f"unmatched token {token}")
        if token == r"\\":
            if self.peek() == "[":
                self.literal("[", "]")
            return [ROW]
        if token in {r"\[", r"\("}:
            return self.sequence({r"\[": r"\]", r"\(": r"\)"}[token])
        if token == r"\begin":
            return self.environment(self.literal())
        name = token[1:] if token.startswith("\\") else ""
        if name in {"label", "tag", "hspace", "vspace"}:
            if self.peek() == "*":
                self.pop()
            value = self.literal()
            if name == "tag":
                self.tags.append(value)
            return []
        if SIZING.fullmatch(token):
            self.fence_depth += (name == "left") - (name == "right")
            if self.fence_depth < 0:
                raise ValueError("unmatched right fence")
            delimiter = self.pop()
            return [] if delimiter == "." else self.atom(delimiter)
        if name == "lefteqn":
            return list(self.argument())
        if name in {"frac", "dfrac", "tfrac", "cfrac"}:
            if name == "cfrac" and self.peek() == "[":
                self.literal("[", "]")
            return [("frac", self.argument(), self.argument())]
        if name in {"binom", "dbinom", "tbinom"}:
            return [("binomial", self.argument(), self.argument())]
        if name == "sqrt":
            root = ()
            if self.peek() == "[":
                self.pop()
                root = tuple(self.sequence("]"))
                if root == (("atom", "2"),):
                    root = ()
            return [("root", root, self.argument())]
        if name in STYLE:
            return [("style", STYLE[name], self.argument())]
        if name in TEXT or name == "operatorname":
            star = name == "operatorname" and self.peek() == "*"
            if star:
                self.pop()
            raw = self.literal()
            if "$" in raw or r"\(" in raw:
                return [("text_with_math", name, " ".join(raw.split()))]
            literal_text = " ".join(raw.split())
            return [("operator" if name == "operatorname" else name, literal_text)]
        if name in OPERATORS:
            if name == "pmod":
                return [("pmod", self.argument())]
            return [("operator", name)]
        if name in ACCENT:
            return [("accent", ACCENT[name], self.argument())]
        if name in {"bra", "ket", "braket", "Bra", "Ket", "Braket"}:
            value = list(self.argument())
            bar = ("atom", "|")
            mode = name.lower()
            return ([("atom", "⟨")] if mode != "ket" else [bar]) + value + (
                [bar] if mode == "bra" else [("atom", "⟩")])
        if name in OTHER_ARITY:
            children = tuple(self.argument() for _ in range(OTHER_ARITY[name]))
            if name == "substack":
                children = row_runs(children[0], final_punctuation=False)
            return [(name, children)]
        if name == "not":
            child = self.argument()
            if len(child) == 1 and child[0][0] == "atom":
                replacement = {"=": "≠", "∈": "∉", "≤": "≰", "≥": "≱"}.get(child[0][1])
                if replacement:
                    return [("atom", replacement)]
            return [("not", child)]
        if token == "&":
            return [("alignment",)]
        if token in {"$", "'"}:
            raise ValueError(f"unexpected math token {token}")
        known = glyph(token)
        if known is not None:
            return [known]
        self.unknown.add(token)
        return [("opaque", token)]

    def sequence(self, stop=None, env=None, grid=False):
        """Collect nodes to the correct delimiter, retaining grid cell boundaries."""
        out = []
        while token := self.peek():
            if token == stop:
                self.pop()
                if env is None or self.literal() == env:
                    return out
                raise ValueError("environment mismatch")
            if token[1:] in STYLE_DECL and token.startswith("\\"):
                self.pop()
                body = self.sequence(stop, env, grid)
                return out + [("style", STYLE[STYLE_DECL[token[1:]]], tuple(body))]
            if token in {"^", "_", "'", "′", "″", "‴"}:
                if not out or out[-1] in {ROW, ("alignment",)}:
                    raise ValueError("script without base")
                out[-1] = self.scripts(out[-1])
                continue
            self.pop()
            if token == "&" and not grid:
                continue
            out.extend(self.atom(token))
        if stop:
            raise ValueError(f"unclosed {env or stop}")
        return out

    def scripts(self, base):
        """Attach grouped scripts and prime runs to the preceding mathematical atom."""
        sub = sup = ()
        while token := self.peek():
            if token not in {"^", "_", "'", "′", "″", "‴"}:
                break
            self.pop()
            if token == "_":
                if sub:
                    raise ValueError("duplicate subscript")
                sub = self.argument()
            elif token == "^":
                value = self.argument()
                if sup and not all(item == ("atom", "′") for item in sup):
                    raise ValueError("duplicate superscript")
                sup += value
            else:
                sup += (("atom", "′"),) * {"″": 2, "‴": 3}.get(token, 1)
        return ("script", base, sub, sup)

    def environment(self, name):
        """Parse aligned displays and rectangular grids with different layout roles."""
        mode = name.rstrip("*")
        if mode not in WRAPPER and mode not in GRID:
            self.unknown.add(r"\begin{" + name + "}")
        if self.peek() == "[" and mode in (GRID | WRAPPER):
            self.literal("[", "]")
        spec = ""
        if mode in {"array", "alignat", "alignedat"}:
            spec = self.literal()
        aligned = mode in {"align", "aligned", "split", "flalign", "alignat", "alignedat", "eqnarray"}
        body = self.sequence(r"\end", name, grid=mode in GRID or aligned)
        if mode not in GRID:
            return alignment_rows(body) if aligned else body
        rows, cells, content = [], [], []
        for node in (*body, ROW):
            if node in {ROW, ("alignment",)}:
                if content or cells or node != ROW:
                    cells.append(tuple(content))
                content = []
                if node == ROW and cells:
                    rows.append(tuple(cells))
                    cells = []
            else:
                content.append(node)
        if not rows:
            raise ValueError("empty grid")
        columns = "".join(spec.split())
        matrix_spec = bool(re.fullmatch(r"[lcr]+", columns)) and all(len(row) == len(columns) for row in rows)
        if mode in GRID_FENCES:
            fences = GRID_FENCES[mode]
            grid_node = ("grid", "", tuple(rows))
            return [("atom", fences[0]), grid_node, ("atom", fences[1])] if fences else [grid_node]
        if mode == "cases":
            return [("atom", "{"), ("grid", "", tuple(rows))]
        return [("grid", "" if mode == "smallmatrix" or matrix_spec else spec, tuple(rows))]


@lru_cache(maxsize=8192)
def canonicalize(latex):
    """Build a structural key without invoking TeX or inferring missing operators."""
    value = latex.strip()
    for opening, closing in (("$$", "$$"), ("$", "$")):
        if value.startswith(opening) and value.endswith(closing) and len(value) > len(opening) + len(closing):
            value = value[len(opening):-len(closing)]
            break
    parser = Parser(value)
    try:
        nodes = parser.sequence()
        if parser.fence_depth:
            raise ValueError("unclosed left fence")
        while len(nodes) == 1 and nodes[0][0] == "group":
            nodes = nodes[0][1]
        return Structure(row_runs(nodes), tuple(parser.tags), tuple(sorted(parser.unknown)))
    except (ValueError, RecursionError, IndexError, TypeError) as error:
        return Structure((), tuple(parser.tags), tuple(sorted(parser.unknown)), str(error))
