"""Shared notation assembly for adjacent glyphs."""

import re

def join_atoms(atoms):
    """Insert a delimiter when adjacent glyphs could extend a control word."""
    out = ""
    for atom in atoms:
        if atom[:1].isalpha() and re.search(r"\\[A-Za-z]+$", out):
            out += " "
        out += atom
    return out.strip()
