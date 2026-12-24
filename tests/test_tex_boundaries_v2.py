"""Regression tests for display offsets and malformed TeX recovery."""
import unittest

from astra.sources.tex_boundaries_v2 import bounded_displays


class DisplayBoundaryTests(unittest.TestCase):
    def test_escaped_currency_and_inline_math_preserve_display_offsets(self):
        prefix = r"Cost \$5 and \(x\) then "
        source = prefix + r"\[a+b\]$$c$$"
        failures = []
        start = len(prefix)
        self.assertEqual(list(bounded_displays(source, failures)), [
            (start, start + 7, start + 2, start + 5, r"\["),
            (start + 7, start + 12, start + 9, start + 10, "$$"),
        ])
        self.assertEqual(failures, [])

    def test_new_display_replaces_unclosed_display(self):
        source = "Intro\n$$x\n" + r"\begin{align*}y=z\end{align*}"
        failures = []
        (start, end, inner, stop, env), = bounded_displays(source, failures)
        self.assertEqual(source[start:end], r"\begin{align*}y=z\end{align*}")
        self.assertEqual((env, source[inner:stop]), ("align*", "y=z"))
        self.assertEqual(failures, [{
            "line": 2, "boundary_line": 3, "environment": "$$",
            "reason": "display_crosses_document_boundary",
            "boundary": "new display align*",
        }])

    def test_unclosed_nested_split_reports_outer_opening_once_at_eof(self):
        source = r"""Intro
\begin{equation}
\begin{split}
x&=y"""
        failures = []
        self.assertEqual(list(bounded_displays(source, failures)), [])
        self.assertEqual(failures, [{
            "line": 2, "boundary_line": 4, "environment": "equation",
            "reason": "display_crosses_document_boundary",
            "boundary": "end of document",
        }])
