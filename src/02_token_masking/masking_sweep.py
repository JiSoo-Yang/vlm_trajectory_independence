"""Task 3 — ratio sweep for token masking, **generation-based** confidence.

For each sample we build the trajectory truncated at the boundary where the
confidence digit should be emitted, then let the model actually generate the
confidence string. We parse the generated digit(s) and treat that as c.

Why generation (not teacher-forced logit read):
- The previous teacher-forced path used find_digit_token_after with an
  offset_mapping built without accounting for image-token expansion, so the
  reported digit position was shifted by 3 tokens and we were reading logits
  at the </confidence> closing-tag position, not the digit position.
- Even with the position fixed, '10' is a multi-token sequence ('1' then '0')
  so a single-step logit read cannot distinguish '1' (digit one) from the
  start of '10'. The slot-correction kludge in the plot script forced the
  '1' interpretation to mean '10', which conflicts with actual generation
  output (mix of 8/9/10 across samples).

For VL-Cal (think_split), one generation step covers both the vision and
reasoning confidences: the model emits e.g.
'<vision_confidence>9</vision_confidence>\n<reasoning_confidence>10</reasoning_confidence>\n</confidence>'.
We regex-parse both digits and compute c_hol = 2*c_vis*c_reas/(c_vis+c_reas).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

# masking_lib.py lives in the same directory as this file.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from masking_lib import (  # type: ignore
    PROMPT_THINK_ONLY,
    PROMPT_THINK_SPLIT,
    build_choices_block,
    build_region_map,
)


MASK_RATIOS = [0.0, 0.25, 0.50, 0.75, 1.0]


# ============ truncated assistant builders ============
def build_assistant_truncated_qwen3(t_self: str, a_self: str) -> str:
    """Assistant content ending right at '<confidence>\n' (model generates from here)."""
    return (
        f"<think>\n{t_self}\n</think>\n\n"
        f"\\boxed{{{a_self}}}\n\n"
        f"<confidence>\n"
    )


def build_assistant_truncated_vlcal(v_self: str, r_self: str, a_self: str,
                                     analysis_self: str = "") -> str:
    analysis_block = ""
    if analysis_self:
        analysis_block = f"\n\n<analysis>\n{analysis_self}\n</analysis>"
    return (
        f"<vision>\n{v_self}\n</vision>\n\n"
        f"<reasoning>\n{r_self}\n</reasoning>\n\n"
        f"\\boxed{{{a_self}}}"
        f"{analysis_block}\n\n"
        f"<confidence>\n"
    )


def build_user_prompt(prompt_format: str, question: str, choices) -> str:
    cb = build_choices_block(choices, question)
    tpl = PROMPT_THINK_ONLY if prompt_format == "think_only" else PROMPT_THINK_SPLIT
    return tpl.format(question=question, choices_block=cb)


# ============ input prep (no digit_pos; fixed offset alignment) ============
def prepare_inputs(processor, image, user_prompt, assistant_text):
    """Build inputs ending at the confidence-generation boundary.
    Returns (inputs, region_map, image_set). The trailing <|im_end|> added by
    the chat template is stripped so generation can continue."""
    tokenizer = processor.tokenizer
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_prompt}]},
        {"role": "assistant", "content": assistant_text},
    ]
    chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    chat_text = chat_text.rstrip()
    if chat_text.endswith("<|im_end|>"):
        chat_text = chat_text[:-len("<|im_end|>")].rstrip("\n")

    inputs = processor(text=[chat_text], images=[image], return_tensors="pt", padding=True)
    input_ids = inputs["input_ids"][0].tolist()
    seq_len = len(input_ids)

    image_pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    vision_start_id = tokenizer.convert_tokens_to_ids("<|vision_start|>")
    vision_end_id = tokenizer.convert_tokens_to_ids("<|vision_end|>")
    image_set = set()
    in_block = False
    for i, tid in enumerate(input_ids):
        if tid == vision_start_id:
            in_block = True; image_set.add(i); continue
        if tid == vision_end_id:
            image_set.add(i); in_block = False; continue
        if in_block or tid == image_pad_id:
            image_set.add(i)

    # Offset alignment. The text tokenization of chat_text contains a single
    # <|image_pad|> per image (and <|vision_start|>/<|vision_end|>); the
    # processor-expanded input_ids has many image_pad tokens. We skip the
    # image-related tokens in BOTH sides so the non-image tokens line up.
    text_enc = tokenizer(chat_text, return_offsets_mapping=True, add_special_tokens=False)
    text_offset = text_enc["offset_mapping"]
    text_ids = text_enc["input_ids"]
    text_img_token_ids = {vision_start_id, vision_end_id, image_pad_id}

    full_offset = []
    ti = 0
    for i, tid in enumerate(input_ids):
        if i in image_set:
            full_offset.append((-1, -1))
            continue
        # Skip image-related tokens in text_enc (they are part of the
        # collapsed image span; input_ids expanded them already).
        while ti < len(text_ids) and text_ids[ti] in text_img_token_ids:
            ti += 1
        if ti < len(text_offset):
            full_offset.append(text_offset[ti])
            ti += 1
        else:
            full_offset.append((-1, -1))

    region_map = build_region_map(chat_text, full_offset, seq_len, image_set)
    return inputs, region_map, image_set


def get_target_region_names(prompt_format):
    if prompt_format == "think_only":
        return {"Think"}
    return {"Vision", "Reasoning"}


def collect_region_indices(region_map, target_names, image_set):
    return [i for i, r in enumerate(region_map)
            if r in target_names and i not in image_set]


# ============ generation ============
def _replicate_inputs(inputs, B, attn):
    """Build a batched input dict where input_ids/non-attention tensors are
    replicated B times and attention_mask is the supplied (B, T) tensor."""
    new = {"input_ids": inputs["input_ids"].expand(B, -1).contiguous(),
           "attention_mask": attn}
    for k, v in inputs.items():
        if k in ("input_ids", "attention_mask"):
            continue
        if torch.is_tensor(v):
            new[k] = v.repeat(B, *([1] * (v.ndim - 1)))
        else:
            new[k] = v
    return {k: (v.cuda() if hasattr(v, "cuda") else v) for k, v in new.items()}


def generate_attn_ablate_batched(model, processor, inputs, mask_indices_per_ratio,
                                  max_new_tokens):
    """Generate confidence text for each ratio in one batched call (B=len)."""
    tokenizer = processor.tokenizer
    B = len(mask_indices_per_ratio)
    base_attn = inputs["attention_mask"][0]
    attn = base_attn.unsqueeze(0).expand(B, -1).contiguous().clone()
    for b, mi in enumerate(mask_indices_per_ratio):
        if mi:
            attn[b, mi] = 0
    gen_inputs = _replicate_inputs(inputs, B, attn)
    prefix_len = gen_inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(
            **gen_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False, temperature=None, top_p=None,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            use_cache=True,
        )
    gen_tokens = out[:, prefix_len:]
    return [tokenizer.decode(gen_tokens[b], skip_special_tokens=False) for b in range(B)]


def generate_deletion(model, processor, inputs, mask_indices, max_new_tokens):
    tokenizer = processor.tokenizer
    T = inputs["input_ids"].shape[1]
    if not mask_indices:
        del_inputs = {k: (v.cuda() if hasattr(v, "cuda") else v)
                      for k, v in inputs.items()}
    else:
        keep = sorted(set(range(T)) - set(mask_indices))
        idx_tensor = torch.tensor(keep, dtype=torch.long,
                                  device=inputs["input_ids"].device)
        del_inputs = {}
        for k, v in inputs.items():
            if torch.is_tensor(v) and v.ndim >= 2 and v.shape[1] == T:
                del_inputs[k] = v.index_select(1, idx_tensor)
            else:
                del_inputs[k] = v
        del_inputs = {k: (v.cuda() if hasattr(v, "cuda") else v)
                      for k, v in del_inputs.items()}
    prefix_len = del_inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(
            **del_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False, temperature=None, top_p=None,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            use_cache=True,
        )
    gen_tokens = out[0, prefix_len:]
    return tokenizer.decode(gen_tokens, skip_special_tokens=False)


# ============ parsing ============
NAN = float("nan")


def parse_confidence_qwen3(text: str):
    """Return (digit_int_or_None, c_float_in_0_1_or_NaN)."""
    m = re.search(r"(\d+)", text)
    if m is None:
        return None, NAN
    val = int(m.group(1))
    if val < 0 or val > 10:
        return val, NAN
    return val, val / 10.0


def parse_confidences_vlcal(text: str):
    """Return (c_vis_int, c_reas_int, c_vis_norm, c_reas_norm, c_hol_norm)."""
    m_vis = re.search(r"<vision_confidence>\s*(\d+)", text)
    m_reas = re.search(r"<reasoning_confidence>\s*(\d+)", text)
    vc = int(m_vis.group(1)) if m_vis else None
    rc = int(m_reas.group(1)) if m_reas else None
    if vc is None or rc is None:
        return vc, rc, NAN, NAN, NAN
    if not (0 <= vc <= 10) or not (0 <= rc <= 10):
        return vc, rc, NAN, NAN, NAN
    if vc + rc == 0:
        h = 0.0
    else:
        h = 2.0 * vc * rc / (vc + rc)
    return vc, rc, vc / 10.0, rc / 10.0, h / 10.0


def make_entry(model_kind, prompt_format, text, n_mask, n_region):
    if prompt_format == "think_only":
        digit, c = parse_confidence_qwen3(text)
        return {
            "mu": c,
            "c": c,
            "digit": digit,
            "n_masked": n_mask,
            "n_region": n_region,
            "generated": text[:120],
        }
    else:
        vc, rc, vcn, rcn, h = parse_confidences_vlcal(text)
        return {
            "mu": h,
            "c": h,
            "c_vis": vcn,
            "c_reas": rcn,
            "digit_vis": vc,
            "digit_reas": rc,
            "n_masked": n_mask,
            "n_region": n_region,
            "generated": text[:200],
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_kind", required=True, choices=["base", "vlcal"])
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--self_traj_jsonl", required=True)
    ap.add_argument("--samples_jsonl", default="/home/irteam/js/data/grounding_eval/samples.jsonl")
    ap.add_argument("--out_dir", default="/home/irteam/js/to_the_tracecal/results/task3_full_ratio")
    ap.add_argument("--max_image_side", type=int, default=1024)
    ap.add_argument("--shard", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_new_tokens_qwen3", type=int, default=6)
    ap.add_argument("--max_new_tokens_vlcal", type=int, default=40)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = [json.loads(l) for l in open(args.self_traj_jsonl)]
    prompt_format = selected[0].get("prompt_format")
    if args.shard:
        rank, world = (int(x) for x in args.shard.split("/"))
        selected = selected[rank::world]
        suffix = f"_shard{rank}of{world}"
    else:
        suffix = ""
    print(f"[gen-ratio] loaded {len(selected)} samples, prompt_format={prompt_format}, kind={args.model_kind}")

    choices_lookup = {}
    for line in open(args.samples_jsonl):
        d = json.loads(line)
        choices_lookup[d["id"]] = d.get("choices")

    print(f"[gen-ratio] loading model {args.model_path}")
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path, dtype=torch.bfloat16, trust_remote_code=True,
        attn_implementation="eager",
    ).cuda().eval()

    max_new = args.max_new_tokens_qwen3 if prompt_format == "think_only" else args.max_new_tokens_vlcal
    target_names = get_target_region_names(prompt_format)

    records = []
    n_done = 0
    n_skip = 0
    for rec in selected:
        try:
            image = Image.open(rec["image_path"]).convert("RGB")
            if max(image.size) > args.max_image_side:
                image.thumbnail((args.max_image_side, args.max_image_side))
            choices = choices_lookup.get(rec["id"], None)
            user_prompt = build_user_prompt(prompt_format, rec["question"], choices)
            if prompt_format == "think_only":
                assistant_text = build_assistant_truncated_qwen3(
                    rec["t_self"], str(rec["a_self"]))
            else:
                assistant_text = build_assistant_truncated_vlcal(
                    rec["v_self"], rec["r_self"], str(rec["a_self"]),
                    rec.get("analysis_self", "")
                )
            inputs, region_map, image_set = prepare_inputs(
                processor, image, user_prompt, assistant_text)
            region_idx = collect_region_indices(region_map, target_names, image_set)
            if not region_idx:
                n_skip += 1
                continue

            # Nested masking: shuffle once, take prefixes per ratio
            rng = random.Random(args.seed + hash(rec["id"]) % (2 ** 31))
            shuffled = rng.sample(region_idx, len(region_idx))
            ratio_n_mask = []
            for ratio in MASK_RATIOS:
                if ratio == 0.0:
                    ratio_n_mask.append(0)
                else:
                    n = int(round(len(region_idx) * ratio))
                    if n == 0:
                        n = 1
                    ratio_n_mask.append(n)

            ablations = {"attn_ablate": {}, "deletion": {}}

            # attn_ablate: all 5 ratios in one batched generate
            attn_mask_indices = [shuffled[:n] for n in ratio_n_mask]
            gen_texts = generate_attn_ablate_batched(
                model, processor, inputs, attn_mask_indices, max_new_tokens=max_new)
            for b_idx, ratio in enumerate(MASK_RATIOS):
                entry = make_entry(args.model_kind, prompt_format,
                                   gen_texts[b_idx], ratio_n_mask[b_idx],
                                   len(region_idx))
                ablations["attn_ablate"][f"{ratio:.2f}"] = entry

            base_mu = ablations["attn_ablate"]["0.00"]["mu"]
            for ratio in MASK_RATIOS:
                e = ablations["attn_ablate"][f"{ratio:.2f}"]
                e["delta_mu"] = (e["mu"] - base_mu
                                 if np.isfinite(e["mu"]) and np.isfinite(base_mu)
                                 else NAN)

            # deletion: separate generate per ratio (input length differs)
            for b_idx, ratio in enumerate(MASK_RATIOS):
                if ratio == 0.0:
                    ablations["deletion"]["0.00"] = dict(
                        ablations["attn_ablate"]["0.00"])
                    continue
                n_mask = ratio_n_mask[b_idx]
                text = generate_deletion(model, processor, inputs,
                                         shuffled[:n_mask],
                                         max_new_tokens=max_new)
                entry = make_entry(args.model_kind, prompt_format, text,
                                   n_mask, len(region_idx))
                entry["delta_mu"] = (entry["mu"] - base_mu
                                     if np.isfinite(entry["mu"]) and np.isfinite(base_mu)
                                     else NAN)
                ablations["deletion"][f"{ratio:.2f}"] = entry

            rec_out = {
                "id": rec["id"],
                "category": rec.get("category", ""),
                "prompt_format": prompt_format,
                "baseline_mu": base_mu,
                "ablations": ablations,
            }
            records.append(rec_out)
            n_done += 1
            if n_done % 25 == 0:
                print(f"  [{n_done}/{len(selected)}]")
        except Exception as e:
            n_skip += 1
            print(f"  [skip {rec.get('id','?')}] {e}")

    out_path = out_dir / f"token_masking_ratio_{args.model_name}{suffix}.json"
    with open(out_path, "w") as f:
        json.dump(records, f, indent=2)
    print(f"[gen-ratio] saved {out_path} (done={n_done}, skip={n_skip})")


if __name__ == "__main__":
    main()
