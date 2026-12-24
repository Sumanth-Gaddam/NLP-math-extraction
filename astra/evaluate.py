"""Token normalization for lexical definition evaluation."""

import re


STOP_WORDS = set("the a an of for in to and or is are its their by with on at from as that which this these each any all some set".split())


def content_tokens(phrase):
    """Apply the expert note's formula removal, hyphen joining and crude stemming."""
    phrase = re.sub(r"\$[^$]*\$", " ", phrase.lower())
    phrase = re.sub(r"(?<=[a-z])\s*[-‐‑–]\s*(?=[a-z])", "", phrase)
    stems = set()
    for word in re.findall(r"[a-z][a-z-]+", phrase):
        if len(word) < 3 or word in STOP_WORDS:
            continue
        if word.endswith("ies"):
            word = word[:-3] + "y"
        else:
            for ending in ("ing", "ed", "es", "s"):
                if word.endswith(ending) and len(word) - len(ending) >= 4:
                    word = word[:-len(ending)]
                    break
        stems.add(word)
    return stems
