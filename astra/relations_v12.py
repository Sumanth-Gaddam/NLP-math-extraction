"""Archived v28 equation-pair representation and scorer."""

from collections import Counter, defaultdict
import re

import numpy as np

from . import relations as v11
from .schema import math_node


COMPONENTS = v11.COMPONENTS


NORMALIZE = re.compile(r"\s+|\\[,;:!]|\\quad|\\qquad|~|\\(?:left|right)(?![A-Za-z])|[.,;]$")


class PairFeatures:
    """Reuse the original corpus representations to score new PDF review proposals."""

    def __init__(self, dataset, inventory):
        """Freeze dataset representations for deterministic pair scoring."""
        self.rows = dataset["equations"]
        meanings = defaultdict(dict)
        for key, row in sorted(dataset["symbols"].items()):
            for value in row["meanings"]:
                meanings[value["paper_id"]][key] = value["meaning"].lower()
        self.meanings = meanings
        self.feat = {}
        for record in inventory:
            eid = record["eq_id"]
            row = self.rows[eid]
            pid = record["paper_id"]
            atoms = [a for frag in record["relation_mathml"] for a in v11.baseline(math_node(frag))]
            syms = set(row["symbols"])
            info = (row["info"] or "").strip()
            core = " ".join([row["name"] or ""] + [meanings[pid].get(key, "") for key in row["symbols"]])
            self.feat[eid] = {"atoms": atoms, "raw": v11.tuples(atoms, "tok", Counter()),
                              "uni": v11.tuples(atoms, "uni", Counter()), "syms": syms,
                              "text": v11.words(core+" "+info), "core": v11.words(core), "info": info}
        self.tvec = v11.tfidf_tuples({e: v["raw"] for e, v in self.feat.items()})
        self.vec = v11.tfidf({e: v["text"] for e, v in self.feat.items()})
        self.cvec = v11.tfidf({e: v["core"] for e, v in self.feat.items()})

    def components(self, a, b):
        """Compute structural, symbol and contextual similarity features."""
        x, y = self.feat[a], self.feat[b]
        shared, union = x["syms"] & y["syms"], x["syms"] | y["syms"]
        pa, pb = (eid.rsplit("-", 1)[0] for eid in (a, b))
        if pa == pb:
            symbol = len(shared) / len(union) if union else 0.
        else:
            ma, mb = self.meanings[pa], self.meanings[pb]
            signal = sum(float(bool(set(v11.words(ma[s])) & set(v11.words(mb[s]))))
                         if s in ma and s in mb else .25 for s in sorted(shared))
            symbol = signal / len(union) if union else 0.
        if x["info"] and x["info"] == y["info"]:
            text = v11.cosine(self.cvec[a], self.cvec[b]) if min(len(set(m["core"])) for m in (x, y)) >= 2 else 0.
        else:
            text = v11.cosine(self.vec[a], self.vec[b]) if min(len(set(m["text"])) for m in (x, y)) >= 4 else 0.
        return np.asarray([v11.dice(x["raw"], y["raw"]), v11.dice(x["uni"], y["uni"]),
                           v11.cosine(self.tvec[a], self.tvec[b]), symbol, text])

    def archived_model(self, a, b, values, silver):
        """Apply the archived fusion threshold and original opposition rule."""
        if NORMALIZE.sub("", self.rows[a]["equation"]) == NORMALIZE.sub("", self.rows[b]["equation"]) or values[0] >= .98:
            return 1.
        weights = [silver["model_selection"]["weights_used"][k] for k in COMPONENTS]
        tau = silver["calibration"]["zero_threshold_random_p95"]
        value = float(np.clip((values @ weights - tau)/max(1e-12, 1-tau), 0., 1.))
        if values[1] >= .6 and v11.opposition(self.feat[a], self.feat[b]):
            return -max(value, float(values[1]))
        return value
