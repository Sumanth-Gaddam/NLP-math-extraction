"""Shared TeX argument parsing and dataset identifier patterns."""

import re


EQ_ID = re.compile(r"^\d{4}\.\d{4,5}-\d+$")


REL_KEY = re.compile(r"^(\d{4}\.\d{4,5}-\d+)REL(\d{4}\.\d{4,5}-\d+)$")


GREEK = set("alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa varkappa lambda mu nu xi "
            "pi varpi rho varrho sigma varsigma tau upsilon phi varphi chi psi omega Gamma Delta Theta Lambda Xi "
            "Pi Sigma Upsilon Phi Psi Omega ell hbar imath jmath".split())


OLD_FONTS = {"cal": "mathcal", "bf": "mathbf", "rm": None, "it": None, "sf": "mathsf", "tt": "mathtt", "mit": None}


FONTS = {"mathbf": "mathbf", "bm": "mathbf", "boldsymbol": "mathbf", "textbf": "mathbf", "mathbfit": "mathbf",
         "mathcal": "mathcal", "mathscr": "mathcal", "mathbb": "mathbb", "mathfrak": "mathfrak",
         "mathsf": "mathsf", "mathtt": "mathtt", "mathit": None, "mathnormal": None}


ACCENT = {"hat": "hat", "widehat": "hat", "tilde": "tilde", "widetilde": "tilde", "bar": "bar",
          "overline": "bar", "vec": "vec", "overrightarrow": "vec", "dot": "dot", "ddot": "ddot",
          "check": "check", "breve": "breve", "acute": "acute", "grave": "grave", "mathring": "ring"}


TEXTLIKE = {"text", "textrm", "textit", "mbox", "operatorname", "textsf", "texttt", "textnormal", "mathop",
            "label", "tag", "ref", "eqref", "cite", "hspace", "vspace", "color", "textcolor", "phantom",
            "hphantom", "vphantom", "mathrm", "si", "unit", "qty", "num", "SI"}


EXPONENT = re.compile(r"^(-?\d+(\.\d+)?|T|\\top|\\intercal|\\dagger|\\dag|-1|H|\\mathsf\{T\}|\\mathrm\{T\}|"
                      r"\\frac\{\d+\}\{\d+\}|-\\frac\{\d+\}\{\d+\}|\d+/\d+)$")


def group(tokens: list[str], i: int) -> tuple[list, int]:
    """Parse a braced TeX group.

    Parameters
    ----------
    tokens : list of str
        LaTeX tokens.
    i : int
        Index of the opening brace.

    Returns
    -------
    tuple
        Inner tokens and the index after the group.
    """
    depth, j = 0, i
    while j < len(tokens):
        if tokens[j] == "{":
            depth += 1
        elif tokens[j] == "}":
            depth -= 1
            if depth == 0:
                return tokens[i + 1:j], j + 1
        j += 1
    return tokens[i + 1:], len(tokens)


def argument(tokens: list[str], i: int) -> tuple[list, int]:
    """Read a grouped or single-token TeX argument.

    Parameters
    ----------
    tokens : list of str
        LaTeX tokens.
    i : int
        Start index of the argument.

    Returns
    -------
    tuple
        Argument tokens and the following index.
    """
    if i < len(tokens) and tokens[i] == "{":
        return group(tokens, i)
    return (tokens[i:i + 1], i + 1) if i < len(tokens) else ([], i)
