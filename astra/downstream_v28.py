"""Score registered equation pairs and prepare paired RAG prompts."""

from hashlib import sha256
import json

from . import rag
from .html_primary_v14 import valid_context
from .relations_v12 import PairFeatures, COMPONENTS
from .step33_publish_v11 import retrieval_inputs
from .validate import REL_KEY


def score_pairs(dataset, inventory, config):
    """Report available registered pairs and the IDs missing from a partial run."""
    features = PairFeatures(dataset, inventory)
    relations, missing = {}, []
    for pair in config["pair_ids"]:
        left, right = REL_KEY.fullmatch(pair).groups()
        if left not in features.rows or right not in features.rows:
            missing.append(pair)
            continue
        components = features.components(left, right)
        score = features.archived_model(left, right, components, config["relation_model"])
        relations[pair] = {
            "metric": round(score, 6),
            "components": dict(zip(COMPONENTS, components.tolist(), strict=True)),
        }
    return relations, missing


def paired_prompts(dataset, questions):
    """Prepare a separate context and control prompt for each registered question."""
    contexts, _ = retrieval_inputs(dataset, list(questions.items()))
    runs = []
    for question_id, question in questions.items():
        context = contexts[question_id]["context"]
        if not valid_context(context, dataset):
            raise ValueError(f"Unverified retrieval context for {question_id}")
        for condition, header in (
            ("with_context", rag.WITH_CONTEXT_HEADER),
            ("no_context", rag.NO_CONTEXT_HEADER),
        ):
            has_context = condition == "with_context"
            prompt = f"{header}\n\nQUESTION:\n{question}"
            if has_context:
                prompt += "\n\nDATASET CONTEXT (JSON):\n" + json.dumps(context, ensure_ascii=False)
            runs.append({
                "run_id": f"html-{question_id}-{condition}",
                "prompt_id": question_id,
                "condition": condition,
                "prompt": prompt,
                "prompt_sha256": sha256(prompt.encode()).hexdigest(),
                "context": context if has_context else None,
                "context_equation_ids": contexts[question_id]["context_equation_ids"] if has_context else [],
            })
    return runs
