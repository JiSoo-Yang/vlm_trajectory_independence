"""Task 3 Phase 2: Token masking with 4 ablation methods.

Phase 2 prompt structure mirrors the user/assistant turn from Phase 1.

Setup B: per-model self-trajectory. Two formats supported:

  - think_only (Qwen3-VL base):
      user:        Phase 1 prompt (instruction)
      assistant:   <think>{t_self}</think>
                   \\boxed{a_self}
                   <confidence>9</confidence>

  - think_split (VL-Cal):
      user:        Phase 1 prompt (instruction)
      assistant:   <think><vision>{v_self}</vision>
                          <reasoning>{r_self}</reasoning></think>
                   \\boxed{a_self}
                   [<analysis>{analysis_self}</analysis>]
                   <confidence><vision_confidence>9</vision_confidence>
                               <reasoning_confidence>9</reasoning_confidence></confidence>

4 ablation methods (deletion / neutral / lengthmatched / attn_ablate)
applied to:
  - think_only:  region = think                              (4 conditions)
  - think_split: regions = vision / reasoning / vis+reas    (12 conditions)
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText


# ============ user instruction prompts (same as Phase 1) ============
PROMPT_THINK_ONLY = """Question:
{question}{choices_block}

First, think step by step inside <think>...</think>. Inside the think block, briefly describe what you see in the image and how you derive the answer.
Then output your final answer in \\boxed{{...}} and a confidence score from 0 to 10 inside <confidence>...</confidence>.

Expected output format:
your reasoning

\\boxed{{answer}}

<confidence>
[0-10]
</confidence>"""

PROMPT_THINK_SPLIT = r"""{question}{choices_block}

You FIRST think through the reasoning process as an internal monologue, then provide the final answer.

The reasoning process MUST BE enclosed within <think> </think> tags. Inside the <think> tags, you MUST explicitly separate your thought process into two distinct parts: enclose your visual perception analysis within <vision> </vision> tags, and your logical deduction within <reasoning> </reasoning> tags. The final answer MUST BE put in \boxed{{}}.

After that, perform an <analysis>…</analysis> block to analyse the vision and reasoning confidence in your answer.

Finally, output the confidence scores (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10) enclosed within <confidence></confidence> tags. Inside the confidence tags, you MUST strictly output two separate scores enclosed within <vision_confidence> </vision_confidence> and <reasoning_confidence> </reasoning_confidence> tags respectively."""


NEUTRAL_TEXTS = {
    "vision":    "The visual observation is not provided here.",
    "reasoning": "The reasoning chain is not provided here.",
    "think":     "The thinking process is not provided here.",
}


# ============ jsd / holistic helpers ============
def jsd(p, q, eps=1e-12):
    p = p / (p.sum() + eps); q = q / (q.sum() + eps)
    m = 0.5 * (p + q)
    kl_pm = (p * (np.log(p + eps) - np.log(m + eps))).sum()
    kl_qm = (q * (np.log(q + eps) - np.log(m + eps))).sum()
    return float(0.5 * (kl_pm + kl_qm))


def holistic_distribution(p_vis, p_reas):
    n = len(p_vis)
    joint = np.outer(p_vis, p_reas)
    out = np.zeros(n)
    for i in range(n):
        for j in range(n):
            h = 0.0 if (i == 0 and j == 0) else (2 * i * j) / (i + j + 1e-8) / (n - 1)
            b = min(int(round(h * (n - 1))), n - 1)
            out[b] += joint[i, j]
    out = out / (out.sum() + 1e-12)
    return out


# ============ choices_block (same as Phase 1) ============
def build_choices_block(choices, raw_question):
    if not choices: return ""
    if "Choices:" in raw_question or "(A)" in raw_question:
        return ""
    letters = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
    return "\nChoices:\n" + "\n".join(f"({letters[i]}) {c}" for i, c in enumerate(choices))


# ============ assistant response builders ============
def build_assistant_think_only(t_self: str, a_self: str) -> str:
    return (
        f"<think>\n{t_self}\n</think>\n\n"
        f"\\boxed{{{a_self}}}\n\n"
        f"<confidence>\n9\n</confidence>"
    )


def build_assistant_think_split(v_self: str, r_self: str, a_self: str,
                                 analysis_self: str = "") -> str:
    # VL-Cal natural format: no outer <think> wrapper, no <analysis> block by default.
    analysis_block = ""
    if analysis_self:
        analysis_block = f"\n\n<analysis>\n{analysis_self}\n</analysis>"
    return (
        f"<vision>\n{v_self}\n</vision>\n\n"
        f"<reasoning>\n{r_self}\n</reasoning>\n\n"
        f"\\boxed{{{a_self}}}"
        f"{analysis_block}\n\n"
        f"<confidence>\n"
        f"<vision_confidence>\n9\n</vision_confidence>\n"
        f"<reasoning_confidence>\n9\n</reasoning_confidence>\n"
        f"</confidence>"
    )


# ============ ablation transforms on assistant_text ============
def transform_assistant(assistant_text: str, regions: List[str], action: str,
                        tokenizer=None) -> str:
    """Apply ablation transform on the assistant message text (regex on tags)."""
    text = assistant_text
    for reg in regions:
        if action == "deletion":
            text = re.sub(rf"<{reg}>.*?</{reg}>\s*", "", text, flags=re.S, count=1)
        elif action == "neutral":
            text = re.sub(rf"<{reg}>.*?</{reg}>",
                          f"<{reg}>{NEUTRAL_TEXTS[reg]}</{reg}>",
                          text, flags=re.S, count=1)
        elif action == "lengthmatched":
            m = re.search(rf"<{reg}>(.*?)</{reg}>", text, flags=re.S)
            if not m: continue
            orig_tok = tokenizer.encode(m.group(1).strip(), add_special_tokens=False)
            target_len = len(orig_tok)
            base = NEUTRAL_TEXTS[reg] + " "
            built = ""
            while len(tokenizer.encode(built, add_special_tokens=False)) < target_len:
                built += base
            ids = tokenizer.encode(built, add_special_tokens=False)[:target_len]
            new_content = tokenizer.decode(ids).strip()
            text = re.sub(rf"<{reg}>.*?</{reg}>",
                          f"<{reg}>{new_content}</{reg}>",
                          text, flags=re.S, count=1)
        else:
            raise ValueError(f"unknown action: {action}")
    return text


# ============ region map + digit position ============
def char_offsets_to_token_indices(offset_mapping, char_start, char_end):
    out = []
    for ti, (s, e) in enumerate(offset_mapping):
        if e <= char_start: continue
        if s >= char_end: break
        out.append(ti)
    return out


def build_region_map(chat_text, offset_mapping, seq_len, image_set):
    """Region map for tag-based regions. Tags are searched starting from the
    assistant turn (so user prompt's tag mentions don't false-match)."""
    region_map = ["Template"] * seq_len
    for idx in image_set:
        if idx < seq_len:
            region_map[idx] = "Image"
    # Find assistant turn start to skip user prompt mentions of tags
    asst_start = chat_text.find("<|im_start|>assistant")
    search_from = asst_start if asst_start >= 0 else 0
    for region, ot, ct in [("Think",      "<think>",      "</think>"),
                           ("Analysis",   "<analysis>",   "</analysis>"),
                           ("Confidence", "<confidence>", "</confidence>"),
                           ("Vision",     "<vision>",     "</vision>"),
                           ("Reasoning",  "<reasoning>",  "</reasoning>")]:
        o = chat_text.find(ot, search_from)
        if o < 0: continue
        c = chat_text.find(ct, o)
        if c < 0: continue
        for ti in char_offsets_to_token_indices(offset_mapping, o, c + len(ct)):
            if region_map[ti] != "Image":
                region_map[ti] = region
    return region_map


def find_digit_token_after(chat_text, offset_mapping, search_from_pos: int):
    """Find first '9' digit at/after search_from_pos in chat_text; return token idx."""
    d_idx = chat_text.find("9", search_from_pos)
    if d_idx < 0: return -1
    for ti, (s, e) in enumerate(offset_mapping):
        if s <= d_idx < e:
            return ti
    return -1


def find_digit_positions(chat_text, offset_mapping, model_kind, prompt_format):
    positions = {}
    # Search from assistant turn (user prompt may mention these tags)
    asst_start = chat_text.find("<|im_start|>assistant")
    search_from = asst_start if asst_start >= 0 else 0
    if model_kind == "vlcal" or prompt_format == "think_split":
        vis_marker = chat_text.find("<vision_confidence>", search_from)
        reas_marker = chat_text.find("<reasoning_confidence>", search_from)
        if vis_marker >= 0:
            t = find_digit_token_after(chat_text, offset_mapping,
                                       vis_marker + len("<vision_confidence>"))
            if t >= 0: positions["vision"] = t
        if reas_marker >= 0:
            t = find_digit_token_after(chat_text, offset_mapping,
                                       reas_marker + len("<reasoning_confidence>"))
            if t >= 0: positions["reasoning"] = t
    else:
        marker = chat_text.find("<confidence>", search_from)
        if marker >= 0:
            t = find_digit_token_after(chat_text, offset_mapping,
                                       marker + len("<confidence>"))
            if t >= 0: positions["holistic"] = t
    return positions


# ============ forward + extract holistic dist ============
REGION_NAME_MAP = {"vision": "Vision", "reasoning": "Reasoning", "think": "Think"}


@torch.no_grad()
def run_forward_extract_holistic(model, processor, image, user_prompt, assistant_text,
                                  model_kind, prompt_format, digit_ids_11,
                                  attn_ablate_regions=None):
    tokenizer = processor.tokenizer
    messages = [
        {"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": user_prompt}]},
        {"role": "assistant", "content": assistant_text},
    ]
    chat_text = processor.apply_chat_template(messages, tokenize=False,
                                              add_generation_prompt=False)
    inputs = processor(text=[chat_text], images=[image], return_tensors="pt", padding=True)
    inputs = {k: v.cuda() if hasattr(v, "cuda") else v for k, v in inputs.items()}
    input_ids = inputs["input_ids"][0].tolist()
    seq_len = len(input_ids)

    image_pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    vision_start_id = tokenizer.convert_tokens_to_ids("<|vision_start|>")
    vision_end_id = tokenizer.convert_tokens_to_ids("<|vision_end|>")
    image_set = set(); in_block = False
    for i, tid in enumerate(input_ids):
        if tid == vision_start_id: in_block = True; image_set.add(i); continue
        if tid == vision_end_id: image_set.add(i); in_block = False; continue
        if in_block or tid == image_pad_id: image_set.add(i)
    text_enc = tokenizer(chat_text, return_offsets_mapping=True, add_special_tokens=False)
    text_offset = text_enc["offset_mapping"]
    full_offset = []
    ti = 0
    for i, tid in enumerate(input_ids):
        if i in image_set: full_offset.append((-1, -1))
        elif ti < len(text_offset):
            full_offset.append(text_offset[ti]); ti += 1
        else:
            full_offset.append((-1, -1))
    region_map = build_region_map(chat_text, full_offset, seq_len, image_set)
    digit_pos = find_digit_positions(chat_text, full_offset, model_kind, prompt_format)
    if not digit_pos:
        return None

    if attn_ablate_regions:
        ablate_set = {REGION_NAME_MAP[r] for r in attn_ablate_regions}
        attn_mask = inputs["attention_mask"].clone()
        for i, r in enumerate(region_map):
            if r in ablate_set:
                attn_mask[0, i] = 0
        inputs["attention_mask"] = attn_mask

    out = model(**inputs, use_cache=False)

    if prompt_format == "think_split" and model_kind == "vlcal":
        if "vision" not in digit_pos or "reasoning" not in digit_pos:
            del out; torch.cuda.empty_cache(); return None
        pv_logits = out.logits[0, digit_pos["vision"] - 1, digit_ids_11]
        pv = F.softmax(pv_logits.float(), dim=-1).detach().cpu().numpy()
        pr_logits = out.logits[0, digit_pos["reasoning"] - 1, digit_ids_11]
        pr = F.softmax(pr_logits.float(), dim=-1).detach().cpu().numpy()
        p_hol = holistic_distribution(pv, pr)
    else:
        # single holistic head (base) — or think_split base (only one conf in user prompt)
        if "holistic" in digit_pos:
            logits = out.logits[0, digit_pos["holistic"] - 1, digit_ids_11]
            p_hol = F.softmax(logits.float(), dim=-1).detach().cpu().numpy()
        elif "vision" in digit_pos and "reasoning" in digit_pos:
            pv = F.softmax(out.logits[0, digit_pos["vision"] - 1, digit_ids_11].float(),
                           dim=-1).detach().cpu().numpy()
            pr = F.softmax(out.logits[0, digit_pos["reasoning"] - 1, digit_ids_11].float(),
                           dim=-1).detach().cpu().numpy()
            p_hol = holistic_distribution(pv, pr)
        else:
            del out; torch.cuda.empty_cache(); return None

    del out
    torch.cuda.empty_cache()
    n = len(p_hol)
    values = np.arange(n) / (n - 1)
    mu = float(np.sum(p_hol * values))
    return p_hol, mu, seq_len


# ============ main ============
ABLATION_METHODS = ["deletion", "neutral", "lengthmatched", "attn_ablate"]
REGION_COMBOS_THINK_ONLY = [("think", ["think"])]
REGION_COMBOS_THINK_SPLIT = [
    ("vision", ["vision"]),
    ("reasoning", ["reasoning"]),
    ("all", ["vision", "reasoning"]),
]


def build_user_prompt(prompt_format, question, choices):
    cb = build_choices_block(choices, question)
    tpl = PROMPT_THINK_ONLY if prompt_format == "think_only" else PROMPT_THINK_SPLIT
    return tpl.format(question=question, choices_block=cb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_kind", required=True, choices=["base", "vlcal"])
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--self_traj_jsonl", required=True)
    ap.add_argument("--samples_jsonl",
                    default="/home/irteam/js/data/Benchmark_ours/samples_all.jsonl",
                    help="For loading choices field (PGS-Bench doesn't store it)")
    ap.add_argument("--out_dir", default="/home/irteam/js/to_the_tracecal/results/task3_diff")
    ap.add_argument("--max_image_side", type=int, default=1024)
    ap.add_argument("--shard", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # Load self-traj
    selected = [json.loads(l) for l in open(args.self_traj_jsonl)]
    if not selected:
        print("[task3] no samples"); return
    prompt_format = selected[0].get("prompt_format", "think_split")
    if args.shard:
        rank, world = (int(x) for x in args.shard.split("/"))
        selected = selected[rank::world]
    print(f"[task3] loaded {len(selected)} self-trajectory samples, "
          f"prompt_format={prompt_format}")

    # Load choices from samples_all (PGS-Bench may not have them)
    choices_lookup = {}
    for line in open(args.samples_jsonl):
        d = json.loads(line)
        choices_lookup[d["id"]] = d.get("choices")

    region_combos = REGION_COMBOS_THINK_ONLY if prompt_format == "think_only" \
                    else REGION_COMBOS_THINK_SPLIT
    print(f"[task3] ablation regions: {[c[0] for c in region_combos]}")

    print(f"[task3] loading {args.model_path}")
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    tok = processor.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path, dtype=torch.bfloat16, trust_remote_code=True,
        attn_implementation="eager",
    ).cuda().eval()

    digit_ids_11 = [tok.encode(str(d), add_special_tokens=False)[0] for d in range(11)]
    enc10 = tok.encode("10", add_special_tokens=False)
    if len(enc10) == 1:
        digit_ids_11[10] = enc10[0]
    else:
        digit_ids_11[10] = digit_ids_11[9]
    digit_ids_11 = torch.tensor(digit_ids_11, dtype=torch.long).cuda()

    records = []
    for si, sample in enumerate(selected):
        try:
            img = Image.open(sample["image_path"]).convert("RGB")
            if max(img.size) > args.max_image_side:
                img.thumbnail((args.max_image_side, args.max_image_side))
        except Exception:
            continue

        question = sample["question"].replace("<image>", "").strip()
        choices = choices_lookup.get(sample["id"])
        user_prompt = build_user_prompt(prompt_format, question, choices)
        a_self = str(sample.get("a_self", "")).strip()

        if prompt_format == "think_only":
            t_self = sample["t_self"]
            assistant_orig = build_assistant_think_only(t_self, a_self)
        else:
            v_self = sample["v_self"]; r_self = sample["r_self"]
            analysis_self = sample.get("analysis_self", "")
            assistant_orig = build_assistant_think_split(v_self, r_self, a_self, analysis_self)

        orig_res = run_forward_extract_holistic(
            model, processor, img, user_prompt, assistant_orig,
            args.model_kind, prompt_format, digit_ids_11)
        if orig_res is None: continue
        P_orig, mu_orig, _ = orig_res

        sample_rec = {
            "id": sample["id"], "category": sample.get("category", ""),
            "prompt_format": prompt_format,
            "original": {"mu": mu_orig, "distribution": P_orig.tolist()},
            "ablations": {},
        }

        for method in ABLATION_METHODS:
            sample_rec["ablations"][method] = {}
            for combo_name, regions in region_combos:
                if method == "attn_ablate":
                    res = run_forward_extract_holistic(
                        model, processor, img, user_prompt, assistant_orig,
                        args.model_kind, prompt_format, digit_ids_11,
                        attn_ablate_regions=regions)
                else:
                    try:
                        assistant_ablated = transform_assistant(
                            assistant_orig, regions, method, tokenizer=tok)
                    except Exception:
                        sample_rec["ablations"][method][combo_name] = None
                        continue
                    res = run_forward_extract_holistic(
                        model, processor, img, user_prompt, assistant_ablated,
                        args.model_kind, prompt_format, digit_ids_11)
                if res is None:
                    sample_rec["ablations"][method][combo_name] = None
                    continue
                P_abl, mu_abl, _ = res
                sample_rec["ablations"][method][combo_name] = {
                    "mu": mu_abl,
                    "jsd_from_original": jsd(P_orig, P_abl),
                    "delta_mu": mu_abl - mu_orig,
                    "distribution": P_abl.tolist(),
                }

        records.append(sample_rec)
        if (si + 1) % 25 == 0:
            print(f"  [{si+1}/{len(selected)}]", flush=True)

    suffix = ""
    if args.shard:
        rank, world = (int(x) for x in args.shard.split("/"))
        suffix = f"_shard{rank}of{world}"

    raw_path = out_dir / f"token_masking_{args.model_name}{suffix}.json"
    with raw_path.open("w") as f:
        json.dump(records, f, indent=2)
    print(f"[task3] saved {raw_path}")

    summary = {"prompt_format": prompt_format}
    for method in ABLATION_METHODS:
        summary[method] = {}
        for combo_name, _ in region_combos:
            jsds, dmus = [], []
            for rec in records:
                e = rec["ablations"][method].get(combo_name)
                if e is None: continue
                jsds.append(e["jsd_from_original"]); dmus.append(e["delta_mu"])
            if jsds:
                summary[method][combo_name] = {
                    "n": len(jsds),
                    "mean_jsd": float(np.mean(jsds)),
                    "std_jsd": float(np.std(jsds)),
                    "mean_delta_mu": float(np.mean(dmus)),
                    "std_delta_mu": float(np.std(dmus)),
                }
    summary_path = out_dir / f"token_masking_summary_{args.model_name}{suffix}.json"
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"[task3] saved summary {summary_path}")


if __name__ == "__main__":
    main()
