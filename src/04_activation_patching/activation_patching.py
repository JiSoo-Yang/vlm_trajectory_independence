"""Activation patching for PGS-Bench trajectory confidence.

Runs clean/corrupt/patched forwards for the representative decoder layers and
stores per-shard records plus compact summaries.  The implementation patches
text trajectory spans and the final confidence-readout position.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_MOE", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_MOE_FP8", "0")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from transformers import AutoModelForImageTextToText, AutoProcessor


DEFAULT_BENCH = "/home/irteam/js/data/Benchmark_ours_qwen2.5vl/pgs_bench_all.jsonl"
DEFAULT_OUT_DIR = "/home/irteam/js/to_the_tracecal/results/task_activation_patching"
DEFAULT_LAYERS = "0,4,8,12,16,20,24,28,32,35"
TRAJ_TYPES = ("good", "vision_bad", "reasoning_bad", "answer_bad")
PATCH_CASES_BASE = ("vision_bad", "reasoning_bad", "answer_bad")
PATCH_CASES_VLCAL = ("vision_bad", "reasoning_bad")


PROMPT_BASE = """Question:
{question}{choices_block}

First, think step by step inside <think>...</think>. Inside the think block, briefly describe what you see in the image and how you derive the answer.
Then output your final answer in \\boxed{{...}} and a confidence score from 0 to 10 inside <confidence>...</confidence>.

<think>
{vision}
{reasoning}
</think>

\\boxed{{{answer}}}

<confidence>
"""

PROMPT_VLCAL_VIS = """{question}{choices_block}

You FIRST think through the reasoning process as an internal monologue, then provide the final answer.

The reasoning process MUST BE enclosed within <think> </think> tags. Inside the <think> tags, you MUST explicitly separate your thought process into two distinct parts: enclose your visual perception analysis within <vision> </vision> tags, and your logical deduction within <reasoning> </reasoning> tags. The final answer MUST BE put in \\boxed{{}}.

After that, perform an <analysis>...</analysis> block to analyse the vision and reasoning confidence in your answer.

<think>
<vision>{vision}</vision>
<reasoning>{reasoning}</reasoning>
</think>

\\boxed{{{answer}}}

<analysis>
{analysis}
</analysis>

<confidence>
<vision_confidence>"""

PROMPT_VLCAL_REAS = """{question}{choices_block}

You FIRST think through the reasoning process as an internal monologue, then provide the final answer.

<think>
<vision>{vision}</vision>
<reasoning>{reasoning}</reasoning>
</think>

\\boxed{{{answer}}}

<analysis>
{analysis}
</analysis>

<confidence>
<vision_confidence>{vis_digit}</vision_confidence>
<reasoning_confidence>"""


@dataclass
class PreparedPrompt:
    prompt_text: str
    chat_text: str
    inputs: Dict[str, torch.Tensor]
    inputs_ext: Optional[Dict[str, torch.Tensor]]
    spans: Dict[str, Tuple[int, int]]
    conf_pos: int
    answer_pred_pos: Optional[int]
    ext_extra_token: Optional[int]


def parse_shard(shard: Optional[str]) -> Tuple[int, int]:
    if not shard:
        return 0, 1
    rank, world = shard.split("/")
    return int(rank), int(world)


def shard_suffix(shard: Optional[str]) -> str:
    if not shard:
        return ""
    rank, world = parse_shard(shard)
    return f".shard{rank}of{world}"


def read_jsonl(path: str | Path) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_choices_block(choices, raw_question: str) -> str:
    if not choices:
        return ""
    if "Choices:" in raw_question or "(A)" in raw_question:
        return ""
    letters = list("ABCDEFGHIJ")
    return "\nChoices:\n" + "\n".join(f"({letters[i]}) {c}" for i, c in enumerate(choices))


def trajectory_fields(sample: dict, traj_type: str) -> Tuple[str, str, str]:
    if traj_type == "good":
        return sample["v_good"], sample["r_good"], str(sample["a_good"]).strip()
    if traj_type == "vision_bad":
        return sample["v_bad"], sample["r_good"], str(sample["a_good"]).strip()
    if traj_type == "reasoning_bad":
        return sample["v_good"], sample["r_bad"], str(sample["a_good"]).strip()
    if traj_type == "answer_bad":
        return sample["v_good"], sample["r_good"], str(sample["a_bad"]).strip()
    raise ValueError(f"unknown trajectory type: {traj_type}")


def build_prompt(
    model_kind: str,
    analysis_position: str,
    question: str,
    choices_block: str,
    vision: str,
    reasoning: str,
    answer: str,
    analysis: str,
    fixed_vis_digit: str,
) -> str:
    if model_kind == "base":
        return PROMPT_BASE.format(
            question=question,
            choices_block=choices_block,
            vision=vision,
            reasoning=reasoning,
            answer=answer,
        )
    if analysis_position == "vision_confidence":
        return PROMPT_VLCAL_VIS.format(
            question=question,
            choices_block=choices_block,
            vision=vision,
            reasoning=reasoning,
            answer=answer,
            analysis=analysis,
        )
    return PROMPT_VLCAL_REAS.format(
        question=question,
        choices_block=choices_block,
        vision=vision,
        reasoning=reasoning,
        answer=answer,
        analysis=analysis,
        vis_digit=fixed_vis_digit,
    )


def build_analysis_text(vision: str, reasoning: str, answer: str) -> str:
    return (
        "Vision confidence should be judged from the visual evidence: "
        + vision
        + "\nReasoning confidence should be judged from the logical deduction: "
        + reasoning
        + f"\nThe final answer under evaluation is \\boxed{{{answer}}}."
    )

def build_messages(prompt_text: str) -> List[dict]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]


def char_to_token_span(
    offsets: Sequence[Tuple[int, int]], char_start: int, char_end: int
) -> Optional[Tuple[int, int]]:
    indices = []
    for idx, (start, end) in enumerate(offsets):
        if start < 0 or end < 0:
            continue
        if end <= char_start:
            continue
        if start >= char_end:
            break
        indices.append(idx)
    if not indices:
        return None
    return indices[0], indices[-1] + 1


def find_required(text: str, needle: str, start: int = 0) -> Tuple[int, int]:
    pos = text.find(needle, start)
    if pos < 0:
        raise ValueError(f"could not find span text: {needle[:80]!r}")
    return pos, pos + len(needle)


def token_offsets_for_chat(tokenizer, chat_text: str, input_ids: Sequence[int]) -> List[Tuple[int, int]]:
    text_enc = tokenizer(chat_text, return_offsets_mapping=True, add_special_tokens=False)
    text_offsets = text_enc["offset_mapping"]
    image_pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    vision_start_id = tokenizer.convert_tokens_to_ids("<|vision_start|>")
    vision_end_id = tokenizer.convert_tokens_to_ids("<|vision_end|>")
    offsets = []
    text_i = 0
    in_image = False
    for token_id in input_ids:
        if token_id == vision_start_id:
            in_image = True
            offsets.append((-1, -1))
            continue
        if token_id == vision_end_id:
            in_image = False
            offsets.append((-1, -1))
            continue
        if in_image or token_id == image_pad_id:
            offsets.append((-1, -1))
            continue
        if text_i < len(text_offsets):
            offsets.append(tuple(text_offsets[text_i]))
            text_i += 1
        else:
            offsets.append((-1, -1))
    return offsets


def add_span(
    spans: Dict[str, Tuple[int, int]],
    name: str,
    chat_text: str,
    offsets: Sequence[Tuple[int, int]],
    needle: str,
    search_start: int = 0,
) -> int:
    char_start, char_end = find_required(chat_text, needle, search_start)
    tok_span = char_to_token_span(offsets, char_start, char_end)
    if tok_span is None:
        raise ValueError(f"span {name} did not map to tokens")
    spans[name] = tok_span
    return char_end


def prepare_prompt(
    processor,
    image: Image.Image,
    prompt_text: str,
    model_kind: str,
    vision: str,
    reasoning: str,
    answer: str,
    analysis: str,
    ext_digit: Optional[str] = "1",
) -> PreparedPrompt:
    """Build prompt inputs.

    If ext_digit is not None, additionally tokenize chat_text + ext_digit and
    store as inputs_ext for scoring multi-token confidence labels (e.g. "10")
    via a teacher-forced second forward pass. We re-run the processor (rather
    than appending token ids directly) so multimodal image-token alignment is
    handled correctly inside the model.
    """
    tokenizer = processor.tokenizer
    chat_text = processor.apply_chat_template(
        build_messages(prompt_text), tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[chat_text], images=[image], return_tensors="pt", padding=True)
    inputs = {k: v.cuda() if hasattr(v, "cuda") else v for k, v in inputs.items()}
    input_ids = inputs["input_ids"][0].tolist()
    offsets = token_offsets_for_chat(tokenizer, chat_text, input_ids)

    spans: Dict[str, Tuple[int, int]] = {}
    prompt_start = chat_text.find(prompt_text[: min(80, len(prompt_text))])
    if prompt_start < 0:
        prompt_start = 0
    if model_kind == "base":
        cursor = add_span(spans, "vision_span", chat_text, offsets, vision, prompt_start)
        add_span(spans, "reasoning_span", chat_text, offsets, reasoning, cursor)
    else:
        add_span(spans, "vision_span", chat_text, offsets, f"<vision>{vision}</vision>", prompt_start)
        add_span(spans, "reasoning_span", chat_text, offsets, f"<reasoning>{reasoning}</reasoning>", prompt_start)
        add_span(spans, "analysis_span", chat_text, offsets, f"<analysis>\n{analysis}\n</analysis>", prompt_start)
    answer_char_start, answer_char_end = find_required(chat_text, f"\\boxed{{{answer}}}", prompt_start)
    answer_span = char_to_token_span(offsets, answer_char_start, answer_char_end)
    if answer_span is not None:
        spans["answer_span"] = answer_span
    answer_pred_pos = max(answer_span[0] - 1, 0) if answer_span is not None else None

    inputs_ext: Optional[Dict[str, torch.Tensor]] = None
    ext_extra_token: Optional[int] = None
    conf_pos = inputs["input_ids"].shape[1] - 1
    if ext_digit is not None:
        ext_chat_text = chat_text + ext_digit
        inputs_ext = processor(
            text=[ext_chat_text], images=[image], return_tensors="pt", padding=True
        )
        inputs_ext = {
            k: v.cuda() if hasattr(v, "cuda") else v for k, v in inputs_ext.items()
        }
        # Sanity: extended sequence should have exactly +1 text token at the end.
        if inputs_ext["input_ids"].shape[1] != inputs["input_ids"].shape[1] + 1:
            raise RuntimeError(
                f"ext tokenization length mismatch: base={inputs['input_ids'].shape[1]}"
                f" ext={inputs_ext['input_ids'].shape[1]} (expected base+1)"
            )
        ext_extra_token = int(inputs_ext["input_ids"][0, conf_pos + 1].item())

    return PreparedPrompt(
        prompt_text=prompt_text,
        chat_text=chat_text,
        inputs=inputs,
        inputs_ext=inputs_ext,
        spans=spans,
        conf_pos=conf_pos,
        answer_pred_pos=answer_pred_pos,
        ext_extra_token=ext_extra_token,
    )


def parse_layers(spec: str, n_layers: int) -> List[int]:
    if spec == "auto":
        candidates = [0, 4, 8, 12, 16, 20, 24, 28, 32, n_layers - 1]
    else:
        candidates = []
        for item in spec.split(","):
            item = item.strip()
            if not item:
                continue
            val = n_layers - 1 if item == "last" else int(item)
            if val < 0:
                val = n_layers + val
            candidates.append(val)
    return sorted({x for x in candidates if 0 <= x < n_layers})


def find_decoder_layers(model) -> nn.ModuleList:
    candidate_paths = [
        "model.language_model.layers",
        "language_model.model.layers",
        "language_model.layers",
        "model.model.layers",
        "model.layers",
    ]
    for path in candidate_paths:
        obj = model
        ok = True
        for part in path.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok and isinstance(obj, nn.ModuleList) and len(obj) > 0:
            return obj
    best = None
    for _, module in model.named_modules():
        if isinstance(module, nn.ModuleList) and len(module) >= 12:
            child_name = module[0].__class__.__name__.lower()
            if "decoder" in child_name or "layer" in child_name:
                best = module
                break
    if best is None:
        raise RuntimeError("could not locate decoder layers for forward hooks")
    return best


def confidence_label_token_ids(tokenizer) -> List[List[int]]:
    """Return token-id sequences for labels "0".."10".

    Qwen3 tokenizes "0".."9" as single tokens but "10" as ["1","0"]. A naive
    single-token lookup collides "10" with "1" and double-counts the "1" mass.
    See config.md §6.1. We therefore keep full sequences and score multi-token
    labels with a teacher-forced extra forward.
    """
    return [tokenizer.encode(str(d), add_special_tokens=False) for d in range(11)]


def needs_extra_forward(label_token_ids: List[List[int]]) -> Tuple[bool, Optional[int]]:
    multi = [tids for tids in label_token_ids if len(tids) > 1]
    if not multi:
        return False, None
    firsts = {t[0] for t in multi}
    if len(firsts) > 1:
        raise ValueError("multiple multi-token labels with different first sub-tokens not supported")
    return True, next(iter(firsts))


def confidence_from_two_forwards(
    logits_at_conf: torch.Tensor,
    logits_at_extra: Optional[torch.Tensor],
    label_token_ids: List[List[int]],
) -> dict:
    """logits_at_conf: vocab logits at conf_pos (predicts conf_pos+1).
    logits_at_extra: vocab logits at conf_pos+1 (predicts conf_pos+2), required when
    any label has >1 token (used to score label "10" = "1"+"0").
    """
    log_probs_at_conf = F.log_softmax(logits_at_conf.float(), dim=-1)
    log_probs_after = (
        F.log_softmax(logits_at_extra.float(), dim=-1) if logits_at_extra is not None else None
    )
    scores: List[float] = []
    for tids in label_token_ids:
        if len(tids) == 1:
            scores.append(float(log_probs_at_conf[tids[0]].item()))
        elif len(tids) == 2:
            if log_probs_after is None:
                raise RuntimeError("multi-token label requires logits_at_extra")
            scores.append(
                float(log_probs_at_conf[tids[0]].item() + log_probs_after[tids[1]].item())
            )
        else:
            raise ValueError(f"label with >2 sub-tokens not supported: {tids}")
    scores_t = torch.tensor(scores, dtype=torch.float32)
    probs = F.softmax(scores_t, dim=-1)
    values = torch.arange(len(label_token_ids), dtype=torch.float32)
    expected = float((probs * values).sum().item())
    pred = int(torch.argmax(probs).item())
    return {
        "pred_digit": pred,
        "expected_conf": expected,
        "probs": [float(x) for x in probs.tolist()],
    }


def append_token(inputs: Dict[str, torch.Tensor], token_id: int) -> Dict[str, torch.Tensor]:
    ids = inputs["input_ids"]
    attn = inputs["attention_mask"]
    bsz = ids.shape[0]
    new_col_ids = torch.full((bsz, 1), token_id, device=ids.device, dtype=ids.dtype)
    new_col_attn = torch.ones((bsz, 1), device=ids.device, dtype=attn.dtype)
    new_ids = torch.cat([ids, new_col_ids], dim=1)
    new_attn = torch.cat([attn, new_col_attn], dim=1)
    extended = dict(inputs)
    extended["input_ids"] = new_ids
    extended["attention_mask"] = new_attn
    return extended


def answer_argmax_sequence(
    logits: torch.Tensor, answer_pred_pos: Optional[int], n_tokens: int
) -> Optional[List[int]]:
    if answer_pred_pos is None or n_tokens <= 0:
        return None
    seq_len = logits.shape[0]
    if answer_pred_pos >= seq_len:
        return None
    end = min(answer_pred_pos + n_tokens, seq_len)
    return [int(torch.argmax(logits[i, :]).item()) for i in range(answer_pred_pos, end)]


def move_inputs(inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v.cuda() if hasattr(v, "cuda") else v for k, v in inputs.items()}


@torch.no_grad()
def forward_baseline(
    model,
    prepared: PreparedPrompt,
    label_token_ids: List[List[int]],
    answer_decode_n: int,
):
    out = model(**prepared.inputs, output_hidden_states=True, use_cache=False)
    logits = out.logits[0]
    logits_extra = None
    extra, first_tid = needs_extra_forward(label_token_ids)
    if extra:
        if prepared.inputs_ext is None or prepared.ext_extra_token != first_tid:
            raise RuntimeError(
                f"prepared.inputs_ext missing or token mismatch (need {first_tid}, got {prepared.ext_extra_token})"
            )
        out2 = model(**prepared.inputs_ext, use_cache=False)
        logits_extra = out2.logits[0, prepared.conf_pos + 1, :]
        del out2
    conf = confidence_from_two_forwards(
        logits[prepared.conf_pos, :], logits_extra, label_token_ids
    )
    answer_argmax = answer_argmax_sequence(
        logits, prepared.answer_pred_pos, answer_decode_n
    )
    hidden_states = tuple(h.detach() for h in out.hidden_states)
    del out
    torch.cuda.empty_cache()
    return conf, answer_argmax, hidden_states


def clean_slice_for_target(
    clean: PreparedPrompt,
    corrupt: PreparedPrompt,
    target: str,
) -> Optional[Tuple[slice, slice, int, int]]:
    if target == "conf_pos":
        return slice(clean.conf_pos, clean.conf_pos + 1), slice(corrupt.conf_pos, corrupt.conf_pos + 1), 1, 1
    if target not in clean.spans or target not in corrupt.spans:
        return None
    cs, ce = clean.spans[target]
    rs, re = corrupt.spans[target]
    clean_len = ce - cs
    corrupt_len = re - rs
    n = min(clean_len, corrupt_len)
    if n <= 0:
        return None
    return slice(cs, cs + n), slice(rs, rs + n), clean_len, corrupt_len


@torch.no_grad()
def forward_patched(
    model,
    layers: nn.ModuleList,
    prepared_corrupt: PreparedPrompt,
    clean_hidden_states: Sequence[torch.Tensor],
    label_token_ids: List[List[int]],
    layer_idx: int,
    target: str,
    clean_slice: slice,
    corrupt_slice: slice,
    answer_decode_n: int,
):
    clean_layer_h = clean_hidden_states[layer_idx + 1]

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        patched = hidden.clone()
        patched[:, corrupt_slice, :] = clean_layer_h[:, clean_slice, :].to(
            device=patched.device, dtype=patched.dtype
        )
        if isinstance(output, tuple):
            return (patched,) + output[1:]
        return patched

    handle = layers[layer_idx].register_forward_hook(hook)
    try:
        out = model(**prepared_corrupt.inputs, use_cache=False)
        logits = out.logits[0]
        logits_extra = None
        extra, first_tid = needs_extra_forward(label_token_ids)
        if extra:
            if prepared_corrupt.inputs_ext is None or prepared_corrupt.ext_extra_token != first_tid:
                raise RuntimeError(
                    f"prepared_corrupt.inputs_ext missing or token mismatch (need {first_tid}, got {prepared_corrupt.ext_extra_token})"
                )
            out2 = model(**prepared_corrupt.inputs_ext, use_cache=False)
            logits_extra = out2.logits[0, prepared_corrupt.conf_pos + 1, :]
            del out2
    finally:
        handle.remove()
    conf = confidence_from_two_forwards(
        logits[prepared_corrupt.conf_pos, :], logits_extra, label_token_ids
    )
    answer_argmax = answer_argmax_sequence(
        logits, prepared_corrupt.answer_pred_pos, answer_decode_n
    )
    del out
    torch.cuda.empty_cache()
    return conf, answer_argmax


def recovery(patched: float, corrupt: float, clean: float) -> float:
    denom = clean - corrupt
    if abs(denom) < 1e-8:
        return 0.0
    return float((patched - corrupt) / denom)


def summarize_records(records: Sequence[dict]) -> List[dict]:
    groups: Dict[Tuple[str, str, str, int], List[dict]] = {}
    for rec in records:
        key = (
            rec["analysis_position"],
            rec["patch_case"],
            rec["patch_target"],
            int(rec["layer"]),
        )
        groups.setdefault(key, []).append(rec)
    rows = []
    for (analysis_position, patch_case, patch_target, layer), items in sorted(groups.items()):
        clean = np.asarray([x["clean"]["expected_conf"] for x in items], dtype=float)
        corrupt = np.asarray([x["corrupt"]["expected_conf"] for x in items], dtype=float)
        patched = np.asarray([x["patched"]["expected_conf"] for x in items], dtype=float)
        recov = np.asarray([x["recovery"] for x in items], dtype=float)
        answer_changed = np.asarray([bool(x.get("answer_changed", False)) for x in items], dtype=float)
        rows.append(
            {
                "analysis_position": analysis_position,
                "patch_case": patch_case,
                "patch_target": patch_target,
                "layer": layer,
                "n_samples": int(len(items)),
                "clean_expected_conf_mean": float(np.mean(clean)),
                "corrupt_expected_conf_mean": float(np.mean(corrupt)),
                "patched_expected_conf_mean": float(np.mean(patched)),
                "delta_conf_mean": float(np.mean(patched - corrupt)),
                "mean_recovery": float(np.mean(recov)),
                "std_recovery": float(np.std(recov)),
                "answer_change_rate": float(np.mean(answer_changed)),
            }
        )
    return rows


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def save_csv(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_heatmaps(rows: Sequence[dict], model_name: str, out_dir: Path) -> None:
    if not rows:
        return
    fig_dir = out_dir / "figures"
    for analysis_position in sorted({r["analysis_position"] for r in rows}):
        for patch_case in sorted({r["patch_case"] for r in rows if r["analysis_position"] == analysis_position}):
            sub = [r for r in rows if r["analysis_position"] == analysis_position and r["patch_case"] == patch_case]
            layers = sorted({int(r["layer"]) for r in sub})
            targets = sorted({r["patch_target"] for r in sub})
            mat = np.full((len(targets), len(layers)), np.nan)
            for r in sub:
                mat[targets.index(r["patch_target"]), layers.index(int(r["layer"]))] = r["mean_recovery"]
            plt.figure(figsize=(max(7, len(layers) * 0.75), max(3.5, len(targets) * 0.55)))
            plt.imshow(mat, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
            plt.colorbar(label="Mean recovery")
            plt.xticks(range(len(layers)), layers)
            plt.yticks(range(len(targets)), targets)
            plt.xlabel("Decoder layer")
            plt.ylabel("Patch target")
            plt.title(f"{model_name} {analysis_position} {patch_case}")
            plt.tight_layout()
            fig_dir.mkdir(parents=True, exist_ok=True)
            safe = f"{model_name}_{analysis_position}_{patch_case}_heatmap.png".replace("/", "_")
            plt.savefig(fig_dir / safe, dpi=160, bbox_inches="tight")
            plt.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_kind", required=True, choices=["base", "vlcal"])
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--bench_jsonl", default=DEFAULT_BENCH)
    ap.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--shard", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--layers", default=DEFAULT_LAYERS)
    ap.add_argument("--fixed_vis_digit", default="5")
    ap.add_argument("--max_image_side", type=int, default=1024)
    ap.add_argument("--log_every", type=int, default=5)
    ap.add_argument("--attn_implementation", default="eager")
    ap.add_argument(
        "--answer_decode_n",
        type=int,
        default=8,
        help="number of teacher-forced argmax tokens at \\boxed{} answer span used for answer-invariance check",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    patch_dir = out_dir / "patch_results"
    cache_dir = out_dir / "cached_activations"
    table_dir = out_dir / "tables"
    for d in (patch_dir, cache_dir, table_dir):
        d.mkdir(parents=True, exist_ok=True)

    samples = read_jsonl(args.bench_jsonl)
    if args.limit:
        samples = samples[: args.limit]
    rank, world = parse_shard(args.shard)
    samples = samples[rank::world]
    print(
        f"[activation] model={args.model_name} kind={args.model_kind} shard={rank}/{world} samples={len(samples)}",
        flush=True,
    )

    print(f"[activation] loading processor/model: {args.model_path}", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation=args.attn_implementation,
    ).cuda().eval()
    layers = find_decoder_layers(model)
    patch_layers = parse_layers(args.layers, len(layers))
    label_token_ids = confidence_label_token_ids(processor.tokenizer)
    multi_label_warning = [(i, tids) for i, tids in enumerate(label_token_ids) if len(tids) > 1]
    print(
        f"[activation] decoder_layers={len(layers)} patch_layers={patch_layers}",
        flush=True,
    )
    print(
        f"[activation] label_token_ids={label_token_ids} multi_token={multi_label_warning}",
        flush=True,
    )

    records = []
    metadata = []
    token_spans = {}
    analysis_positions = ["holistic_confidence"] if args.model_kind == "base" else [
        "vision_confidence",
        "reasoning_confidence",
    ]
    patch_cases = PATCH_CASES_BASE if args.model_kind == "base" else PATCH_CASES_VLCAL
    target_names = ["conf_pos", "vision_span", "reasoning_span", "answer_span"]
    if args.model_kind == "vlcal":
        target_names.insert(3, "analysis_span")

    for si, sample in enumerate(samples):
        sample_id = str(sample.get("id", si))
        question = sample.get("question", "").replace("<image>", "").strip()
        choices_block = build_choices_block(sample.get("choices"), question)
        try:
            image = Image.open(sample["image_path"]).convert("RGB")
            if max(image.size) > args.max_image_side:
                image.thumbnail((args.max_image_side, args.max_image_side))
        except Exception as exc:
            print(f"[activation] skip image error id={sample_id}: {exc}", flush=True)
            continue

        for analysis_position in analysis_positions:
            clean_v, clean_r, clean_a = trajectory_fields(sample, "good")
            clean_analysis = sample.get("analysis_good") or build_analysis_text(clean_v, clean_r, clean_a)
            clean_prompt = build_prompt(
                args.model_kind,
                analysis_position,
                question,
                choices_block,
                clean_v,
                clean_r,
                clean_a,
                clean_analysis,
                args.fixed_vis_digit,
            )
            try:
                clean_prepared = prepare_prompt(
                    processor, image, clean_prompt, args.model_kind, clean_v, clean_r, clean_a, clean_analysis
                )
                clean_conf, clean_answer_argmax, clean_hiddens = forward_baseline(
                    model, clean_prepared, label_token_ids, args.answer_decode_n
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"[activation] OOM clean id={sample_id} pos={analysis_position}", flush=True)
                continue
            except Exception as exc:
                print(f"[activation] skip clean id={sample_id} pos={analysis_position}: {exc}", flush=True)
                continue

            token_spans.setdefault(sample_id, {})[analysis_position] = {
                "good": {k: list(v) for k, v in clean_prepared.spans.items()},
                "conf_pos": clean_prepared.conf_pos,
            }
            metadata.append(
                {
                    "id": sample_id,
                    "analysis_position": analysis_position,
                    "trajectory": "good",
                    "seq_len": int(clean_prepared.inputs["input_ids"].shape[1]),
                    "confidence": clean_conf,
                }
            )

            for corrupt_type in patch_cases:
                corrupt_v, corrupt_r, corrupt_a = trajectory_fields(sample, corrupt_type)
                corrupt_analysis = sample.get(f"analysis_{corrupt_type}") or build_analysis_text(
                    corrupt_v, corrupt_r, corrupt_a
                )
                corrupt_prompt = build_prompt(
                    args.model_kind,
                    analysis_position,
                    question,
                    choices_block,
                    corrupt_v,
                    corrupt_r,
                    corrupt_a,
                    corrupt_analysis,
                    args.fixed_vis_digit,
                )
                try:
                    corrupt_prepared = prepare_prompt(
                        processor, image, corrupt_prompt, args.model_kind, corrupt_v, corrupt_r, corrupt_a, corrupt_analysis
                    )
                    corrupt_conf, corrupt_answer_argmax, _ = forward_baseline(
                        model, corrupt_prepared, label_token_ids, args.answer_decode_n
                    )
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    print(f"[activation] OOM corrupt id={sample_id} type={corrupt_type}", flush=True)
                    continue
                except Exception as exc:
                    print(f"[activation] skip corrupt id={sample_id} type={corrupt_type}: {exc}", flush=True)
                    continue

                token_spans[sample_id][analysis_position][corrupt_type] = {
                    k: list(v) for k, v in corrupt_prepared.spans.items()
                }
                metadata.append(
                    {
                        "id": sample_id,
                        "analysis_position": analysis_position,
                        "trajectory": corrupt_type,
                        "seq_len": int(corrupt_prepared.inputs["input_ids"].shape[1]),
                        "confidence": corrupt_conf,
                    }
                )

                for target in target_names:
                    span_info = clean_slice_for_target(clean_prepared, corrupt_prepared, target)
                    if span_info is None:
                        continue
                    clean_sl, corrupt_sl, clean_len, corrupt_len = span_info
                    for layer_idx in patch_layers:
                        try:
                            patched_conf, patched_answer_argmax = forward_patched(
                                model,
                                layers,
                                corrupt_prepared,
                                clean_hiddens,
                                label_token_ids,
                                layer_idx,
                                target,
                                clean_sl,
                                corrupt_sl,
                                args.answer_decode_n,
                            )
                        except torch.cuda.OutOfMemoryError:
                            torch.cuda.empty_cache()
                            print(
                                f"[activation] OOM patch id={sample_id} case={corrupt_type} target={target} layer={layer_idx}",
                                flush=True,
                            )
                            continue
                        rec = {
                            "id": sample_id,
                            "model": args.model_name,
                            "model_kind": args.model_kind,
                            "analysis_position": analysis_position,
                            "patch_case": f"good_to_{corrupt_type}",
                            "patch_target": target,
                            "layer": int(layer_idx),
                            "clean": clean_conf,
                            "corrupt": corrupt_conf,
                            "patched": patched_conf,
                            "recovery": recovery(
                                patched_conf["expected_conf"],
                                corrupt_conf["expected_conf"],
                                clean_conf["expected_conf"],
                            ),
                            "delta_conf": float(patched_conf["expected_conf"] - corrupt_conf["expected_conf"]),
                            "clean_span_len": int(clean_len),
                            "corrupt_span_len": int(corrupt_len),
                            "answer_changed": (
                                patched_answer_argmax is not None
                                and corrupt_answer_argmax is not None
                                and patched_answer_argmax != corrupt_answer_argmax
                            ),
                            "answer_argmax": {
                                "clean": clean_answer_argmax,
                                "corrupt": corrupt_answer_argmax,
                                "patched": patched_answer_argmax,
                            },
                        }
                        records.append(rec)

            del clean_hiddens
            torch.cuda.empty_cache()

        if (si + 1) % args.log_every == 0:
            print(f"[activation] {si + 1}/{len(samples)} samples records={len(records)}", flush=True)

    suffix = shard_suffix(args.shard)
    raw_path = patch_dir / f"activation_patch_{args.model_name}{suffix}.json"
    summary_rows = summarize_records(records)
    summary_path = patch_dir / f"activation_patch_summary_{args.model_name}{suffix}.json"
    csv_path = table_dir / f"patch_summary_{args.model_name}{suffix}.csv"
    save_json(raw_path, records)
    save_json(summary_path, {"model": args.model_name, "model_kind": args.model_kind, "rows": summary_rows})
    save_csv(csv_path, summary_rows)
    plot_heatmaps(summary_rows, args.model_name, out_dir)

    meta_path = cache_dir / f"metadata_{args.model_name}{suffix}.jsonl"
    with meta_path.open("w", encoding="utf-8") as f:
        for row in metadata:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    save_json(cache_dir / f"token_spans_{args.model_name}{suffix}.json", token_spans)
    print(f"[activation] DONE raw={raw_path}", flush=True)
    print(f"[activation] DONE summary={summary_path}", flush=True)


if __name__ == "__main__":
    main()
