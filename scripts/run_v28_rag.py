"""Run one prepared v28 RAG condition with an independently installed local model."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter

from astra._io import read_json

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True, help=f"Local snapshot of {MODEL_ID} at {REVISION}")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("run_id")
    args = parser.parse_args()
    if not re.fullmatch(r"html-P[1-8]-(with_context|no_context)", args.run_id):
        parser.error("Choose a run ID from the prompt file")
    runs = {run["run_id"]: run for run in read_json(args.prompts)["runs"]}
    if args.run_id not in runs:
        parser.error("Run is absent from the prompt file")
    row = runs[args.run_id]
    if sha256(row["prompt"].encode()).hexdigest() != row["prompt_sha256"]:
        parser.error("Prompt SHA-256 mismatch")
    if args.model_dir.name != REVISION or not (args.model_dir / "config.json").is_file():
        parser.error("Supply the local model snapshot directory named by the registered revision")
    target = args.output / f"RUN_{args.run_id}.json"
    if target.exists():
        parser.error(f"Output already exists: {target}")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

    if not torch.cuda.is_available():
        parser.error("RAG generation requires a CUDA device")
    set_seed(120)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, local_files_only=True, device_map={"": 0},
        dtype=torch.float16, quantization_config=quantization,
    ).eval()
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True,
    )
    inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to("cuda:0")
    started = perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, max_new_tokens=512)
    torch.cuda.synchronize()
    completion = output[0, inputs["input_ids"].shape[-1]:]
    answer = tokenizer.decode(completion, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    if not answer.strip():
        parser.exit(1, "The model generated an empty answer.\n")
    args.output.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as file:
        json.dump({**row, "answer": answer, "model": MODEL_ID, "snapshot_directory_revision": REVISION,
                   "generated_tokens": len(completion), "seed": 120, "max_new_tokens": 512,
                   "do_sample": False, "runtime_seconds": round(perf_counter() - started, 3),
                   "rendered_prompt_sha256": sha256(rendered.encode()).hexdigest()},
                  file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
