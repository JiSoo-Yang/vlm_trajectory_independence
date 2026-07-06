#!/usr/bin/env python
"""Pre-generate diverse answer candidates per open-ended sample via top-p sampling.

ADVICE-style: for each open-ended question, generate N=30 stochastic answers from
the target model. These become the answer pool used in the answer_only PartA
variation. MC samples are skipped (their distractors come from `choices`).

Output schema (one row per open-ended sample):
  {"id": "...", "answers": ["3", "3.5", "5", ...], "raw": [...] }
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import List, Optional

from PIL import Image


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--samples", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--max_tokens", type=int, default=32)
    p.add_argument("--max_image_side", type=int, default=768)
    p.add_argument("--max_model_len", type=int, default=4096)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--limit", type=int, default=-1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--world_size", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def read_jsonl(path):
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def load_image(rec, max_side):
    p = rec.get("image_path")
    if not p or not os.path.exists(p):
        return None
    img = Image.open(p).convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    return img


def render_question(rec):
    q = rec.get("question") or rec.get("problem") or ""
    return q


def parse_short_answer(text: str) -> str:
    """Extract a short answer from a generation."""
    s = text.strip()
    if not s:
        return ""
    # cut at common terminators
    for term in ["\n\n", "\n", ".\n", "Answer:", "<|im_end|>", "</answer>"]:
        i = s.find(term)
        if i > 0:
            s = s[:i].strip()
    # strip leading "Answer:" or similar
    s = re.sub(r"^(answer|the answer is|=)\s*[:=]?\s*", "", s, flags=re.I).strip()
    s = s.strip(".\"'`")
    # cap length
    if len(s) > 60:
        s = s[:60].strip()
    return s


def main():
    args = parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    samples = read_jsonl(args.samples)
    if args.limit > 0:
        samples = samples[: args.limit]
    samples = samples[args.shard :: args.world_size]

    open_ended = [s for s in samples if not (isinstance(s.get("choices"), list) and len(s["choices"]) > 0)]
    print(f"[data] total={len(samples)}  open-ended={len(open_ended)}  (skipping MC since they use choices)")

    from vllm import LLM, SamplingParams
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(args.model_path)
    llm = LLM(
        model=args.model_path, dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        limit_mm_per_prompt={"image": 1},
        seed=args.seed,
    )
    sampling = SamplingParams(
        n=args.n,
        temperature=args.temperature, top_p=args.top_p,
        max_tokens=args.max_tokens,
        stop=["\n\n", "<|im_end|>"],
    )

    # build prompts
    prompts = []
    refs = []
    for rec in open_ended:
        image = load_image(rec, args.max_image_side)
        q = render_question(rec)
        user_text = f"{q}\n\nProvide only the final short answer (a single number, letter, word, or phrase). Do not show steps."
        content = [{"type": "image"}, {"type": "text", "text": user_text}] if image else [{"type": "text", "text": user_text}]
        messages = [{"role": "user", "content": content}]
        prompt_str = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        req = {"prompt": prompt_str}
        if image is not None:
            req["multi_modal_data"] = {"image": image}
        prompts.append(req)
        refs.append(rec)

    print(f"[vllm] generating {len(prompts)} prompts × n={args.n}")
    outputs = llm.generate(prompts, sampling)

    fout = open(args.output, "w")
    for rec, output in zip(refs, outputs):
        gens = [o.text for o in output.outputs]
        parsed = [parse_short_answer(g) for g in gens]
        # dedup but preserve order
        seen = set()
        unique = []
        for a in parsed:
            if a and a not in seen:
                seen.add(a); unique.append(a)
        row = {
            "id": rec.get("id"),
            "n_gen": len(parsed),
            "n_unique": len(unique),
            "answers": unique,
            "raw_first": gens[0][:120] if gens else "",
        }
        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
    fout.close()
    print(f"[done] {args.output}")


if __name__ == "__main__":
    main()
