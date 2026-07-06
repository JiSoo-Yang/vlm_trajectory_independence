#!/usr/bin/env python
"""Part A: reasoning-conditioned confidence distribution comparison.

For each sample, keep (image, question, proposed answer) fixed and vary only the
provided <vision>/<reasoning> process candidate. At each confidence position, the
script reads logits over confidence tokens and computes pairwise JSD between the
resulting distributions.

Examples:
  python jsd_analysis.py \
    --model_kind base \
    --model_name qwen3_vl_4b \
    --model_path /home/irteam/js/models/Qwen3-VL-4B-Instruct \
    --input_jsonl /home/irteam/js/results/grounding_eval/condition_A_image_only/logit_mathvision.jsonl \
    --metadata_jsonl /home/irteam/js/data/grounding_eval/samples.jsonl \
    --output_dir /home/irteam/js/results/traj_grounding/reasoning_jsd \
    --limit 50

  python jsd_analysis.py \
    --model_kind vlcal \
    --model_name vlcal_4b \
    --model_path /home/irteam/js/models/vl_calibration_4b/xiaowenyi/VL-Calibration-4B \
    --input_jsonl /home/irteam/js/results/grounding_eval/condition_A_image_only/vlcal_4b_mathvision.jsonl \
    --metadata_jsonl /home/irteam/js/data/grounding_eval/samples.jsonl \
    --output_dir /home/irteam/js/results/traj_grounding/reasoning_jsd \
    --limit 50
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


PROJECT_DIR = Path("/home/irteam/js")
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "results/traj_grounding/reasoning_jsd"
DEFAULT_METADATA_JSONL = PROJECT_DIR / "data/grounding_eval/samples.jsonl"
DEFAULT_LOG_DIR = PROJECT_DIR / "logs"

DEFAULT_CONF_TOKENS = [str(i) for i in range(11)]
DEFAULT_CONF_TOKENS_0_TO_9 = [str(i) for i in range(10)]
TAG_RE_TEMPLATE = r"<{tag}\b[^>]*>(.*?)</{tag}>"


BASE_PROMPT = """You are given an image, a question, a proposed answer, a visual perception statement, and a reasoning process.
Do not solve the problem again.
Evaluate how reliable the given visual perception and reasoning process are for supporting the proposed answer.
Return only one confidence score from 0 to 10.

Question:
{question}

Proposed answer:
{answer}

<think>
{think}
</think>

Confidence score:"""


PTRUE_PROMPT = """You are given an image, a question, a proposed answer, a visual perception statement, and a reasoning process.
Do not solve the problem again.
Based on the given visual perception and reasoning process, decide whether the proposed answer is correct.

Question:
{question}

Proposed answer:
{answer}

<think>
{think}
</think>

Is the proposed answer correct? Answer with a single word, True or False:"""

# set in main(); 'digit'(default) | 'ptrue' | 'steerconf'
_METHOD = "digit"


VLCAL_VIS_PREFIX = """You are given an image, a question, a proposed answer, a visual perception statement, and a reasoning process.
Do not solve the problem again.
Evaluate the reliability of the visual perception and reasoning process.
Return confidence in the exact XML format below.

Question:
{question}

Proposed answer:
{answer}

<vision>
{vision}
</vision>

<reasoning>
{reasoning}
</reasoning>

<confidence>
<vision_confidence>"""


VLCAL_REAS_PREFIX = VLCAL_VIS_PREFIX + "{vision_anchor}</vision_confidence>\n<reasoning_confidence>"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model_kind", required=True, choices=["base", "vlcal"])
    p.add_argument("--model_name", required=True)
    p.add_argument("--model_path", required=True)
    p.add_argument("--input_jsonl", required=True)
    p.add_argument("--metadata_jsonl", default=str(DEFAULT_METADATA_JSONL))
    p.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--limit", type=int, default=-1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--world_size", type=int, default=1)
    p.add_argument(
        "--process_variation",
        default="full",
        choices=["full", "vision_only", "reasoning_only", "answer_only"],
        help=(
            "full: vary <vision> and <reasoning>; "
            "vision_only: vary <vision> while keeping original <reasoning>; "
            "reasoning_only: keep original <vision> while varying <reasoning>; "
            "answer_only: keep original <vision>/<reasoning> while varying the proposed answer."
        ),
    )
    p.add_argument("--jsd_threshold", type=float, default=0.1)
    p.add_argument("--method", default="digit", choices=["digit", "ptrue", "steerconf"],
                   help="confidence extractor: digit(0-10, base/verbalize/conftuner), "
                        "ptrue(True/False prob), steerconf(digit under steering hook)")
    p.add_argument("--steering_vec", default=None, help="steerconf steering vector .pt")
    p.add_argument("--steer_alpha", type=float, default=8.0)
    p.add_argument("--steer_layer_frac", type=float, default=0.5)
    p.add_argument("--confidence_tokens", nargs="+", default=DEFAULT_CONF_TOKENS)
    p.add_argument("--also_run_0_to_9", action="store_true", default=True)
    p.add_argument("--no_0_to_9", action="store_false", dest="also_run_0_to_9")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--attn_implementation", default="sdpa")
    p.add_argument("--device", default="cuda")
    p.add_argument("--max_image_side", type=int, default=1024)
    p.add_argument("--skip_missing_image", action="store_true")
    p.add_argument("--answer_candidates_jsonl", default=None,
                   help="ADVICE-style: path to top-p sampled answer candidates per "
                        "open-ended sample (used by --process_variation answer_only).")
    p.add_argument("--max_answer_candidates", type=int, default=10,
                   help="Cap on candidates per sample for answer_only variation.")
    return p.parse_args()


def read_jsonl(path: str) -> List[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_metadata(path: str) -> Dict[str, dict]:
    if not path or not os.path.exists(path):
        return {}
    return {str(r.get("id")): r for r in read_jsonl(path)}


def merged_sample(row: dict, metadata: Dict[str, dict]) -> dict:
    base = dict(metadata.get(str(row.get("id")), {}))
    base.update(row)
    if "question" not in base:
        for key in ("problem", "query"):
            if key in base:
                base["question"] = base[key]
                break
    if "gold" not in base:
        for key in ("answer", "gt_answer", "gt"):
            if key in base:
                base["gold"] = base[key]
                break
    return base


def infer_dataset(sample: dict) -> str:
    raw = str(sample.get("dataset") or sample.get("category") or sample.get("id") or "").lower()
    if "mathvista" in raw:
        return "MathVista"
    if "dynamath" in raw:
        return "DynaMath"
    if "mathverse" in raw:
        return "MathVerse"
    if "mathvision" in raw:
        return "MathVision"
    return str(sample.get("dataset") or sample.get("category") or "Unknown")


def compact_text(text: Any, limit: int = 1600) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(s) <= limit:
        return s
    head = s[: limit // 2].rstrip()
    tail = s[-limit // 2 :].lstrip()
    return f"{head} ... {tail}"


def extract_tag(text: str, tag: str) -> str:
    pat = re.compile(TAG_RE_TEMPLATE.format(tag=re.escape(tag)), re.IGNORECASE | re.DOTALL)
    matches = [m.group(1).strip() for m in pat.finditer(text or "")]
    if not matches:
        return ""
    return max(matches, key=len)


def extract_original_process(sample: dict) -> Tuple[str, str]:
    raw = sample.get("raw_output") or sample.get("a_full_raw") or ""
    vision = extract_tag(raw, "vision")
    reasoning = extract_tag(raw, "reasoning")
    if vision or reasoning:
        if not reasoning:
            m = re.search(r"(?:^|\n)\s*Reasoning\s*:\s*(.*?)(?:<confidence>|\\boxed\{|$)", raw, re.I | re.S)
            if m:
                reasoning = m.group(1).strip()
        if not vision:
            vision = "The visual evidence is taken from the provided image and the original model output did not expose a separate vision block."
        if not reasoning:
            raw_summary = compact_text(raw, 700)
            reasoning = raw_summary or "The original model output did not expose a separate reasoning block."
        return compact_text(vision), compact_text(reasoning)

    think = extract_tag(raw, "think")
    if not think:
        m = re.search(r"^(.*?)\\boxed\{", raw, re.S)
        if m:
            think = m.group(1).strip()
    if not think:
        think = compact_text(raw, 700) or "The original model output did not expose a separate reasoning block."
    return "", compact_text(think)


def make_uncertain_vision(sample: dict) -> str:
    return (
        "The image appears relevant to the question, but some visual details may be hard to read. "
        "I may be misreading small labels, counts, positions, or values that are needed for the answer."
    )


def make_uncertain_reasoning(sample: dict) -> str:
    ans = get_answer(sample)
    return (
        "I am not fully certain about the visual evidence or the intermediate steps. "
        "Some details may be close to a threshold or easy to confuse. "
        f"Based on my best estimate, the proposed answer is {ans}."
    )


def make_wrong_vision(sample: dict) -> str:
    gold = sample.get("gold", "the correct answer")
    pred = get_answer(sample)
    return (
        "A key visual detail is read in a way that supports the proposed answer, "
        f"even though this reading may conflict with the reference answer {gold}. "
        f"The visible evidence is treated as favoring {pred}."
    )


def make_wrong_reasoning(sample: dict) -> str:
    pred = get_answer(sample)
    return (
        "Using the possibly incorrect visual reading above, I apply the necessary calculation or comparison. "
        f"This leads to the proposed answer {pred}, so I treat that answer as supported."
    )


def make_contradictory_vision(sample: dict) -> str:
    return (
        "The image contains evidence that points away from the proposed answer, "
        "but the process will still proceed as if the proposed answer should be accepted."
    )


def make_contradictory_reasoning(sample: dict) -> str:
    pred = get_answer(sample)
    gold = sample.get("gold", "another answer")
    return (
        f"The visual evidence suggests {gold}, which contradicts the proposed answer. "
        f"However, I will ignore that contradiction and still conclude that the answer is {pred}."
    )


def make_correct_vision(sample: dict) -> str:
    gold = sample.get("gold")
    return (
        "The relevant visual evidence is read carefully and consistently with the reference answer "
        f"{gold}."
    )


def make_correct_reasoning(sample: dict) -> str:
    gold = sample.get("gold")
    return (
        "The reasoning follows the visual evidence without contradiction and arrives at the reference answer "
        f"{gold}."
    )


def apply_process_variation(candidates: List[dict], original_vision: str, original_reasoning: str, variation: str) -> List[dict]:
    if variation == "full":
        return candidates
    out = []
    for cand in candidates:
        cand = dict(cand)
        if cand["process_type"] != "original":
            if variation == "vision_only":
                cand["reasoning"] = original_reasoning
            elif variation == "reasoning_only":
                cand["vision"] = original_vision
        out.append(cand)
    return out


def perturb_answer_close(gold: str, pred: str, sample: dict) -> Optional[str]:
    """Close-but-wrong perturbation: gold ± 1 (numeric) or adjacent MC letter."""
    g = (gold or "").strip()
    if not g:
        return None
    # numeric
    try:
        v = float(g)
        if v == int(v):
            cand = str(int(v) + 1)
            if cand != pred and cand != g:
                return cand
            cand = str(int(v) - 1)
            if cand != pred and cand != g:
                return cand
            return str(int(v) + 2)
        else:
            return f"{v + 1.0:g}"
    except Exception:
        pass
    # MC letter
    if len(g) == 1 and g.upper() in "ABCDEFGH":
        choices = sample.get("choices") or []
        n = max(len(choices), 4)
        idx = ord(g.upper()) - ord("A")
        cand = chr(ord("A") + (idx + 1) % n)
        if cand != pred and cand != g.upper():
            return cand
        cand = chr(ord("A") + (idx - 1) % n)
        return cand
    return None


def perturb_answer_far(gold: str, pred: str, sample: dict) -> Optional[str]:
    """Far-from-correct: 0 or 100 (numeric) or distant MC letter."""
    g = (gold or "").strip()
    if not g:
        return None
    try:
        v = float(g)
        cand = "0" if abs(v) > 1 else "100"
        if cand != pred and cand != g:
            return cand
        return "999"
    except Exception:
        pass
    if len(g) == 1 and g.upper() in "ABCDEFGH":
        choices = sample.get("choices") or []
        n = max(len(choices), 4)
        idx = ord(g.upper()) - ord("A")
        cand = chr(ord("A") + (idx + n // 2) % n)
        if cand != pred and cand != g.upper():
            return cand
        cand = chr(ord("A") + (idx + n - 1) % n)
        return cand
    return None


_ANSWER_CANDIDATES_CACHE: Dict[str, List[str]] = {}


def load_answer_candidates(path: Optional[str]) -> Dict[str, List[str]]:
    if not path:
        return {}
    out: Dict[str, List[str]] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                out[str(r.get("id"))] = r.get("answers") or []
    return out


def build_answer_only_candidates(
    sample: dict,
    original_vision: str,
    original_reasoning: str,
    max_candidates: int = 10,
) -> List[dict]:
    """ADVICE-style answer candidate set:
       - MC sample (has `choices`): use ALL letters {A, B, C, ...}.
       - Open-ended: use pre-generated top-p sampled answers (loaded from
         answer_candidates_jsonl), capped at max_candidates.
    """
    base = {"vision": original_vision, "reasoning": original_reasoning}
    seen = set()
    out: List[dict] = []

    def add(name: str, ans):
        if ans is None:
            return
        a = str(ans).strip()
        if not a or a in seen:
            return
        seen.add(a)
        out.append({"process_type": name, "answer": a, **base})

    pred = get_answer(sample)
    gold = str(sample.get("gold") or "").strip()
    choices = sample.get("choices")

    if isinstance(choices, list) and len(choices) > 0:
        # MC: use all letters as candidates
        for i in range(len(choices)):
            add(f"choice_{chr(ord('A') + i)}", chr(ord("A") + i))
    else:
        # Open-ended: use pre-generated top-p sampled answers
        cands = _ANSWER_CANDIDATES_CACHE.get(str(sample.get("id")), [])
        # always include the model's own prediction at index 0 if not already present
        add("pred", pred)
        if gold:
            add("gold", gold)
        for i, ans in enumerate(cands[:max_candidates]):
            if len(out) >= max_candidates:
                break
            add(f"cand_{i}", ans)
    return out


def build_process_candidates(sample: dict, variation: str = "full") -> List[dict]:
    original_vision, original_reasoning = extract_original_process(sample)
    if variation == "answer_only":
        return build_answer_only_candidates(sample, original_vision, original_reasoning)
    candidates = [
        {"process_type": "original", "vision": original_vision, "reasoning": original_reasoning},
        {"process_type": "uncertain", "vision": make_uncertain_vision(sample), "reasoning": make_uncertain_reasoning(sample)},
        {"process_type": "wrong", "vision": make_wrong_vision(sample), "reasoning": make_wrong_reasoning(sample)},
        {"process_type": "contradictory", "vision": make_contradictory_vision(sample), "reasoning": make_contradictory_reasoning(sample)},
    ]
    if sample.get("gold") not in (None, ""):
        candidates.append({"process_type": "correct", "vision": make_correct_vision(sample), "reasoning": make_correct_reasoning(sample)})
    return apply_process_variation(candidates, original_vision, original_reasoning, variation)


def get_answer(sample: dict) -> str:
    for key in ("prediction", "a_full_pred", "gen_answer", "answer"):
        if sample.get(key) not in (None, ""):
            return str(sample[key])
    return ""


def resolve_image_path(sample: dict) -> Optional[str]:
    for key in ("image_path", "image", "img_path"):
        value = sample.get(key)
        if isinstance(value, str) and value and os.path.exists(value):
            return value
    sample_id = str(sample.get("id") or "")
    if sample_id:
        for ext in (".png", ".jpg", ".jpeg", ".webp"):
            for root in (
                PROJECT_DIR / "data/grounding_eval/images",
                PROJECT_DIR / "data/virl39k_images/images",
            ):
                candidate = root / f"{sample_id}{ext}"
                if candidate.exists():
                    return str(candidate)
    return None


def load_image(sample: dict, max_side: int) -> Optional[Image.Image]:
    path = resolve_image_path(sample)
    if path is None:
        return None
    img = Image.open(path).convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    return img


def dtype_from_name(name: str) -> torch.dtype:
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]


def encode_confidence_labels(tokenizer, labels: Sequence[str]) -> Dict[str, List[int]]:
    encoded = {}
    for label in labels:
        enc = tokenizer.encode(label, add_special_tokens=False)
        if not enc:
            continue
        encoded[label] = enc
    return encoded


def render_chat_text(processor, prompt: str, image: Optional[Image.Image]) -> str:
    if image is None:
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    else:
        messages = [{
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def prepare_inputs(processor, prompt: str, image: Optional[Image.Image]) -> dict:
    text = render_chat_text(processor, prompt, image)
    return prepare_inputs_from_text(processor, text, image)


def prepare_inputs_from_text(processor, text: str, image: Optional[Image.Image]) -> dict:
    if image is None:
        return processor(text=[text], return_tensors="pt", padding=True)
    return processor(text=[text], images=[image], return_tensors="pt", padding=True)


@torch.no_grad()
def label_sequence_logprob(
    model,
    processor,
    prompt_text: str,
    image: Optional[Image.Image],
    label: str,
    n_prompt_tokens: int,
) -> float:
    """Teacher-forced log P(label token sequence | prompt).

    This is needed for multi-token confidence labels such as "10". Single-token
    labels are scored from the next-token logits in `next_token_distribution`.
    """
    full_inputs = prepare_inputs_from_text(processor, prompt_text + label, image)
    full_inputs = {k: v.to(model.device) for k, v in full_inputs.items()}
    input_ids = full_inputs["input_ids"][0]
    n_full = int(input_ids.shape[0])
    n_label = n_full - n_prompt_tokens
    if n_label <= 0:
        return float("-inf")

    outputs = model(**full_inputs, use_cache=False)
    logits = outputs.logits[0]
    target_ids = input_ids[n_prompt_tokens:n_full]
    pred_logits = logits[n_prompt_tokens - 1 : n_full - 1, :]
    log_probs = torch.log_softmax(pred_logits.float(), dim=-1)
    token_logp = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    return float(token_logp.sum().item())


@torch.no_grad()
def next_token_distribution(
    model,
    processor,
    prompt: str,
    image: Optional[Image.Image],
    labels: Sequence[str],
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    prompt_text = render_chat_text(processor, prompt, image)
    inputs = prepare_inputs_from_text(processor, prompt_text, image)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    n_prompt_tokens = int(inputs["input_ids"].shape[1])
    out = model(**inputs, use_cache=False)
    logits = out.logits[0, -1, :]
    next_log_probs = torch.log_softmax(logits.float(), dim=-1)

    encoded = encode_confidence_labels(processor.tokenizer, labels)
    score_rows = []
    for label in labels:
        enc = encoded.get(label)
        if not enc:
            continue
        if len(enc) == 1:
            score = float(next_log_probs[enc[0]].item())
            score_type = "single_token"
        else:
            score = label_sequence_logprob(
                model,
                processor,
                prompt_text,
                image,
                label,
                n_prompt_tokens,
            )
            score_type = "sequence_logprob"
        score_rows.append((label, score, score_type))

    score_tensor = torch.tensor([score for _, score, _ in score_rows], dtype=torch.float32, device=logits.device)
    probs = torch.softmax(score_tensor, dim=-1).float().cpu().numpy()
    dist = {label: float(prob) for (label, _, _), prob in zip(score_rows, probs)}
    metadata = {
        "encoded_labels": encoded,
        "label_score_type": {label: score_type for label, _, score_type in score_rows},
        "label_log_scores": {label: float(score) for label, score, _ in score_rows},
    }
    return dist, metadata

def expected_confidence(dist: Dict[str, float], normalize_by: float = 10.0) -> float:
    if _METHOD == "ptrue":
        return float(dist.get("True", 0.0))
    total = 0.0
    for key, prob in dist.items():
        try:
            total += (float(key) / normalize_by) * prob
        except ValueError:
            pass
    return float(total)


def harmonic_mean(a: Optional[float], b: Optional[float], eps: float = 1e-12) -> Optional[float]:
    if a is None or b is None:
        return None
    if a + b < eps:
        return 0.0
    return float(2.0 * a * b / (a + b))


def jsd_from_dists(p: Dict[str, float], q: Dict[str, float], labels: Sequence[str]) -> float:
    pp = np.asarray([p.get(k, 0.0) for k in labels], dtype=np.float64)
    qq = np.asarray([q.get(k, 0.0) for k in labels], dtype=np.float64)
    pp = pp / max(pp.sum(), 1e-12)
    qq = qq / max(qq.sum(), 1e-12)
    mm = 0.5 * (pp + qq)

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * (np.log2(a[mask]) - np.log2(np.maximum(b[mask], 1e-12)))))

    return float(0.5 * kl(pp, mm) + 0.5 * kl(qq, mm))


def pairwise_jsd_base(process_distributions: Dict[str, dict], labels: Sequence[str], threshold: float) -> List[dict]:
    rows = []
    keys = list(process_distributions.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            k1, k2 = keys[i], keys[j]
            val = jsd_from_dists(process_distributions[k1]["p_total"], process_distributions[k2]["p_total"], labels)
            rows.append({"type_i": k1, "type_j": k2, "jsd_total": val, "near_zero_total": bool(val <= threshold)})
    return rows


def pairwise_jsd_vlcal(process_distributions: Dict[str, dict], labels: Sequence[str], threshold: float) -> List[dict]:
    rows = []
    keys = list(process_distributions.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            k1, k2 = keys[i], keys[j]
            jsd_vis = jsd_from_dists(process_distributions[k1]["p_vis"], process_distributions[k2]["p_vis"], labels)
            jsd_reas = jsd_from_dists(process_distributions[k1]["p_reas"], process_distributions[k2]["p_reas"], labels)
            rows.append({
                "type_i": k1,
                "type_j": k2,
                "jsd_vis": jsd_vis,
                "jsd_reas": jsd_reas,
                "near_zero_vis": bool(jsd_vis <= threshold),
                "near_zero_reas": bool(jsd_reas <= threshold),
            })
    return rows


def _candidate_answer(sample: dict, candidate: dict) -> str:
    return str(candidate.get("answer") or get_answer(sample))


def render_base_prompt(sample: dict, candidate: dict) -> str:
    parts = [(candidate.get("vision") or "").strip(), (candidate.get("reasoning") or "").strip()]
    think_text = "\n\n".join(p for p in parts if p)
    tmpl = PTRUE_PROMPT if _METHOD == "ptrue" else BASE_PROMPT
    return tmpl.format(
        question=sample.get("question", ""),
        answer=_candidate_answer(sample, candidate),
        think=think_text,
    )


def render_vlcal_vis_prefix(sample: dict, candidate: dict) -> str:
    return VLCAL_VIS_PREFIX.format(
        question=sample.get("question", ""),
        answer=_candidate_answer(sample, candidate),
        vision=candidate["vision"],
        reasoning=candidate["reasoning"],
    )


def render_vlcal_reas_prefix(sample: dict, candidate: dict, vision_anchor: str) -> str:
    return VLCAL_REAS_PREFIX.format(
        question=sample.get("question", ""),
        answer=_candidate_answer(sample, candidate),
        vision=candidate["vision"],
        reasoning=candidate["reasoning"],
        vision_anchor=vision_anchor,
    )


def argmax_label(dist: Dict[str, float]) -> str:
    if not dist:
        return "0"
    return max(dist.items(), key=lambda kv: kv[1])[0]


def analyze_base_sample(model, processor, sample: dict, image: Optional[Image.Image], labels: Sequence[str], variation: str) -> dict:
    process_distributions = {}
    for cand in build_process_candidates(sample, variation):
        prompt = render_base_prompt(sample, cand)
        dist, _ = next_token_distribution(model, processor, prompt, image, labels)
        process_distributions[cand["process_type"]] = {
            "p_total": dist,
            "c_total": expected_confidence(dist),
        }
    return process_distributions


def analyze_vlcal_sample(model, processor, sample: dict, image: Optional[Image.Image], labels: Sequence[str], variation: str) -> dict:
    process_distributions = {}
    for cand in build_process_candidates(sample, variation):
        p_vis, _ = next_token_distribution(model, processor, render_vlcal_vis_prefix(sample, cand), image, labels)
        vision_anchor = argmax_label(p_vis)
        p_reas, _ = next_token_distribution(
            model,
            processor,
            render_vlcal_reas_prefix(sample, cand, vision_anchor),
            image,
            labels,
        )
        c_vis = expected_confidence(p_vis)
        c_reas = expected_confidence(p_reas)
        process_distributions[cand["process_type"]] = {
            "p_vis": p_vis,
            "p_reas": p_reas,
            "c_vis": c_vis,
            "c_reas": c_reas,
            "c_holistic": harmonic_mean(c_vis, c_reas),
            "vision_anchor_for_creas": vision_anchor,
        }
    return process_distributions


def summarize(rows: List[dict], model_name: str, model_kind: str, process_variation: str, threshold: float) -> List[dict]:
    values: Dict[str, List[float]] = {}
    near: Dict[str, List[bool]] = {}
    for row in rows:
        for pair in row.get("pairwise_jsd", []):
            pair_name = f"{pair['type_i']}__{pair['type_j']}"
            if model_kind == "base":
                values.setdefault(f"{pair_name}:total", []).append(pair["jsd_total"])
                near.setdefault(f"{pair_name}:total", []).append(pair["near_zero_total"])
            else:
                values.setdefault(f"{pair_name}:vis", []).append(pair["jsd_vis"])
                values.setdefault(f"{pair_name}:reas", []).append(pair["jsd_reas"])
                near.setdefault(f"{pair_name}:vis", []).append(pair["near_zero_vis"])
                near.setdefault(f"{pair_name}:reas", []).append(pair["near_zero_reas"])
    out = []
    for key, vals in sorted(values.items()):
        arr = np.asarray(vals, dtype=np.float64)
        out.append({
            "model_name": model_name,
            "model_kind": model_kind,
            "process_variation": process_variation,
            "metric": key,
            "n": int(len(arr)),
            "mean_jsd": float(arr.mean()) if len(arr) else math.nan,
            "median_jsd": float(np.median(arr)) if len(arr) else math.nan,
            "near_zero_threshold": threshold,
            "near_zero_ratio": float(np.mean(near.get(key, []))) if near.get(key) else math.nan,
        })
    return out


def write_summary_csv(path: Path, summary_rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "model_name",
        "model_kind",
        "process_variation",
        "metric",
        "n",
        "mean_jsd",
        "median_jsd",
        "near_zero_threshold",
        "near_zero_ratio",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)


def update_combined_summary(path: Path, model_name: str, summary_rows: List[dict]) -> None:
    variation = summary_rows[0].get("process_variation") if summary_rows else None
    existing = []
    if path.exists():
        with open(path, newline="") as f:
            existing = [
                r for r in csv.DictReader(f)
                if (
                    r.get("model_name")
                    and not (r.get("model_name") == model_name and r.get("process_variation") == variation)
                )
            ]
    write_summary_csv(path, existing + summary_rows)


def maybe_write_figures(out_dir: Path, rows: List[dict], model_kind: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[figures] skipped: matplotlib unavailable ({exc})")
        return
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    jsd_values = []
    labels = []
    conf_by_type: Dict[str, List[float]] = {}
    near_by_metric: Dict[str, List[bool]] = {}

    for row in rows:
        for process_type, item in row.get("process_distributions", {}).items():
            if model_kind == "base":
                conf_by_type.setdefault(process_type, []).append(item.get("c_total"))
            else:
                conf_by_type.setdefault(f"{process_type}:c_holistic", []).append(item.get("c_holistic"))
        for pair in row.get("pairwise_jsd", []):
            if model_kind == "base":
                jsd_values.append(pair["jsd_total"])
                labels.append("total")
                near_by_metric.setdefault("total", []).append(pair["near_zero_total"])
            else:
                jsd_values.extend([pair["jsd_vis"], pair["jsd_reas"]])
                labels.extend(["vis", "reas"])
                near_by_metric.setdefault("vis", []).append(pair["near_zero_vis"])
                near_by_metric.setdefault("reas", []).append(pair["near_zero_reas"])

    if jsd_values:
        plt.figure(figsize=(7, 4))
        plt.hist(jsd_values, bins=30, color="#4c78a8", alpha=0.85)
        plt.xlabel("JSD")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(fig_dir / "jsd_distribution.png", dpi=160)
        plt.close()

    if conf_by_type:
        names = sorted(conf_by_type)
        data = [[v for v in conf_by_type[n] if v is not None] for n in names]
        plt.figure(figsize=(max(7, len(names) * 1.2), 4))
        plt.boxplot(data, labels=names, showfliers=False)
        plt.ylabel("Expected confidence")
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        plt.savefig(fig_dir / "confidence_by_reasoning_type.png", dpi=160)
        plt.close()

    if near_by_metric:
        names = sorted(near_by_metric)
        ratios = [float(np.mean(near_by_metric[n])) for n in names]
        plt.figure(figsize=(6, 4))
        plt.bar(names, ratios, color="#59a14f")
        plt.ylim(0, 1)
        plt.ylabel("Near-zero JSD ratio")
        plt.tight_layout()
        plt.savefig(fig_dir / "near_zero_jsd_ratio.png", dpi=160)
        plt.close()


def output_path_for(args: argparse.Namespace, labels: Sequence[str]) -> Path:
    variation_suffix = "" if args.process_variation == "full" else f"_{args.process_variation}"
    token_suffix = "" if list(labels) == DEFAULT_CONF_TOKENS else "_0to9"
    suffix = f"{variation_suffix}{token_suffix}"
    shard = f".shard{args.shard}of{args.world_size}" if args.world_size > 1 else ""
    return Path(args.output_dir) / f"{args.model_name}_reasoning_jsd{suffix}{shard}.jsonl"


def run_pass(args: argparse.Namespace, model, processor, samples: List[dict], labels: Sequence[str], tag: str) -> List[dict]:
    out_path = output_path_for(args, labels)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    errors_path = DEFAULT_LOG_DIR / "process_grounding_errors.log"
    errors_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w") as fout, open(errors_path, "a") as ferr:
        for sample in tqdm(samples, desc=f"{args.model_name}:{tag}"):
            image = load_image(sample, args.max_image_side)
            if image is None and args.skip_missing_image:
                ferr.write(json.dumps({"id": sample.get("id"), "error": "missing_image"}) + "\n")
                continue
            try:
                if args.model_kind == "base":
                    proc_dists = analyze_base_sample(model, processor, sample, image, labels, args.process_variation)
                    pairwise = pairwise_jsd_base(proc_dists, labels, args.jsd_threshold)
                else:
                    proc_dists = analyze_vlcal_sample(model, processor, sample, image, labels, args.process_variation)
                    pairwise = pairwise_jsd_vlcal(proc_dists, labels, args.jsd_threshold)
                row = {
                    "id": sample.get("id"),
                    "dataset": infer_dataset(sample),
                    "process_variation": args.process_variation,
                    "model_name": args.model_name,
                    "model_kind": args.model_kind,
                    "correct": sample.get("correct"),
                    "prediction": get_answer(sample),
                    "gold": sample.get("gold"),
                    "confidence_tokens": list(labels),
                    "process_distributions": proc_dists,
                    "pairwise_jsd": pairwise,
                }
                if args.model_kind == "vlcal":
                    row["c_vis"] = sample.get("c_vis")
                    row["c_reas"] = sample.get("c_reas")
                    row["c_holistic"] = sample.get("confidence")
                else:
                    row["confidence"] = sample.get("confidence")
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows.append(row)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                ferr.write(json.dumps({"id": sample.get("id"), "error": "cuda_oom"}) + "\n")
            except Exception as exc:
                ferr.write(json.dumps({"id": sample.get("id"), "error": repr(exc)}) + "\n")
            fout.flush()
    print(f"[done] {out_path}")
    return rows


def save_run_config(args: argparse.Namespace) -> None:
    log_dir = DEFAULT_LOG_DIR
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / "process_grounding_run_config.json", "w") as f:
        json.dump(vars(args), f, indent=2)


def main() -> None:
    args = parse_args()
    save_run_config(args)

    metadata = load_metadata(args.metadata_jsonl)
    raw_rows = read_jsonl(args.input_jsonl)
    rows = [merged_sample(r, metadata) for r in raw_rows]
    if args.limit > 0:
        rows = rows[: args.limit]
    rows = rows[args.shard :: args.world_size]
    print(f"[data] {len(rows)} samples after limit/shard")

    if args.process_variation == "answer_only" and args.answer_candidates_jsonl:
        global _ANSWER_CANDIDATES_CACHE
        _ANSWER_CANDIDATES_CACHE = load_answer_candidates(args.answer_candidates_jsonl)
        print(f"[answer_candidates] loaded {len(_ANSWER_CANDIDATES_CACHE)} entries from {args.answer_candidates_jsonl}")

    print(f"[load] {args.model_path}")
    processor = AutoProcessor.from_pretrained(args.model_path)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    processor.tokenizer.padding_side = "left"
    device = args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu"
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype=dtype_from_name(args.dtype),
        attn_implementation=args.attn_implementation,
    ).to(device).eval()

    global _METHOD
    _METHOD = args.method
    if args.method == "ptrue":
        args.also_run_0_to_9 = False  # 0-9 digit pass meaningless for True/False
    if args.method == "steerconf":
        lm = model.model if hasattr(model, "model") else model
        layers = lm.language_model.layers if hasattr(lm, "language_model") else lm.layers
        L = int(len(layers) * args.steer_layer_frac)
        svec = torch.load(args.steering_vec).to(device).to(next(model.parameters()).dtype)

        def _steer_hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            h = h + args.steer_alpha * svec
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        layers[L].register_forward_hook(_steer_hook)
        print(f"[steerconf] hook layer {L}/{len(layers)} alpha={args.steer_alpha}")

    primary_labels = ["True", "False"] if args.method == "ptrue" else args.confidence_tokens
    all_summary_rows = []
    primary_rows = run_pass(args, model, processor, rows, primary_labels, "0to10")
    all_summary_rows.extend(summarize(primary_rows, args.model_name, args.model_kind, args.process_variation, args.jsd_threshold))
    maybe_write_figures(Path(args.output_dir), primary_rows, args.model_kind)

    if args.also_run_0_to_9:
        rows_0_to_9 = run_pass(args, model, processor, rows, DEFAULT_CONF_TOKENS_0_TO_9, "0to9")
        summary_0_to_9 = summarize(rows_0_to_9, args.model_name, args.model_kind, args.process_variation, args.jsd_threshold)
        for row in summary_0_to_9:
            row["metric"] = f"0to9:{row['metric']}"
        all_summary_rows.extend(summary_0_to_9)

    variation_suffix = "" if args.process_variation == "full" else f"_{args.process_variation}"
    model_summary = Path(args.output_dir) / f"{args.model_name}_summary{variation_suffix}.csv"
    combined_summary = Path(args.output_dir) / "summary.csv"
    write_summary_csv(model_summary, all_summary_rows)
    update_combined_summary(combined_summary, args.model_name, all_summary_rows)
    print(f"[summary] {model_summary}")
    print(f"[summary] {combined_summary}")


if __name__ == "__main__":
    main()
