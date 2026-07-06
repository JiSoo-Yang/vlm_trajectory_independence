"""Task 3 Phase 1: Generate self-trajectory per model — final prompts (v5).

Per user spec: each model uses its trained output format.

  - think_only (Qwen3-VL base):
      <think>...</think>  \\boxed{X}  <confidence>D</confidence>

  - think_split (VL-Cal):
      <think><vision>...</vision><reasoning>...</reasoning></think>
      \\boxed{X}  <analysis>...</analysis>
      <confidence><vision_confidence>D</vision_confidence>
                  <reasoning_confidence>D</reasoning_confidence></confidence>
"""
from __future__ import annotations
import argparse, json, os, re
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_MOE", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_MOE_FP8", "0")

from PIL import Image
from vllm import LLM, SamplingParams


# Lenient: VL-Cal often forgets closing tags; accept any subsequent major marker as terminator
VISION_RE       = re.compile(
    r"<vision>\s*(.*?)\s*(?:</vision>|<reasoning>|\\boxed|<confidence>|<analysis>)",
    re.S | re.I)
REASONING_RE    = re.compile(
    r"<reasoning>\s*(.*?)\s*(?:</reasoning>|\\boxed|<confidence>|<analysis>)",
    re.S | re.I)
THINK_RE        = re.compile(r"<think>\s*(.*?)\s*</think>",     re.S | re.I)
ANALYSIS_RE     = re.compile(r"<analysis>\s*(.*?)\s*</analysis>", re.S | re.I)
BOXED_RE        = re.compile(r"\\boxed\s*\{\s*(.*?)\s*\}",      re.S)
VIS_CONF_RE     = re.compile(r"<vision_confidence>\s*(\d+)\s*</vision_confidence>", re.S)
REAS_CONF_RE    = re.compile(r"<reasoning_confidence>\s*(\d+)\s*</reasoning_confidence>", re.S)
CONF_RE         = re.compile(r"<confidence>\s*(\d+)\s*</confidence>", re.S)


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


def build_choices_block(choices, raw_question):
    """If raw_question already embeds 'Choices:', return ''.
    Otherwise, format choices as (A)/(B)/... block."""
    if not choices: return ""
    if "Choices:" in raw_question or "(A)" in raw_question:
        return ""
    letters = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
    lines = [f"({letters[i]}) {c}" for i, c in enumerate(choices)]
    return "\nChoices:\n" + "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--prompt_format", required=True, choices=["think_only", "think_split"])
    ap.add_argument("--bench_jsonl",
                    default="/home/irteam/js/data/Benchmark_ours_qwen2.5vl/pgs_bench_all.jsonl")
    ap.add_argument("--samples_jsonl",
                    default="/home/irteam/js/data/Benchmark_ours/samples_all.jsonl",
                    help="Source of question text (PGS-Bench has empty question field)")
    ap.add_argument("--out_dir",
                    default="/home/irteam/js/to_the_tracecal/results/task3_diff/self_traj")
    ap.add_argument("--n_per_family", type=int, default=84)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--max_model_len", type=int, default=12288)
    ap.add_argument("--max_new_tokens", type=int, default=3072)
    ap.add_argument("--tensor_parallel_size", type=int, default=1)
    ap.add_argument("--families", default=None,
                    help="comma-separated family prefixes; default = 6 PGS families")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    FAMILIES = (args.families.split(",") if args.families else
                ["mathvista", "dynamath", "mathverse", "mathvision", "wemath", "geo3k"])

    # Load question text from samples_all (PGS-Bench's question field is empty)
    samples_lookup = {}
    for line in open(args.samples_jsonl):
        d = json.loads(line)
        samples_lookup[d["id"]] = d

    by_fam = defaultdict(list)
    for line in open(args.bench_jsonl):
        r = json.loads(line)
        fam = next((f for f in FAMILIES if r["id"].startswith(f)), None)
        if not fam: continue
        # Enrich with question + choices from samples_all
        sample = samples_lookup.get(r["id"], {})
        r["question"] = sample.get("question", r.get("question", "")).strip()
        r["choices"] = sample.get("choices")
        if not r["question"]:
            continue
        by_fam[fam].append(r)

    import random
    rng = random.Random(args.seed)
    selected = []
    for fam in FAMILIES:
        pool = by_fam[fam]; rng.shuffle(pool)
        selected.extend(pool[:args.n_per_family])
    print(f"[gen] selected {len(selected)} samples")

    prompt_tpl = PROMPT_THINK_ONLY if args.prompt_format == "think_only" else PROMPT_THINK_SPLIT

    conversations = []
    valid = []
    for s in selected:
        try:
            img = Image.open(s["image_path"]).convert("RGB")
            if max(img.size) > 1024:
                img.thumbnail((1024, 1024))
        except Exception:
            continue
        q = s["question"].replace("<image>", "").strip()
        choices_block = build_choices_block(s.get("choices"), q)
        try:
            user_text = prompt_tpl.format(question=q, choices_block=choices_block)
        except (KeyError, IndexError):
            continue
        msgs = [{"role": "user", "content": [
            {"type": "image_pil", "image_pil": img},
            {"type": "text", "text": user_text},
        ]}]
        conversations.append(msgs)
        valid.append(s)
    print(f"[gen] {len(conversations)} images loaded")

    print(f"[gen] loading {args.model_path} (format={args.prompt_format})")
    llm = LLM(model=args.model_path, dtype="bfloat16", trust_remote_code=True,
              gpu_memory_utilization=args.gpu_memory_utilization,
              max_model_len=args.max_model_len, enforce_eager=True,
              tensor_parallel_size=args.tensor_parallel_size,
              limit_mm_per_prompt={"image": 1})
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens,
                        stop=["</confidence>"], include_stop_str_in_output=True)
    print(f"[gen] generating {len(conversations)} trajectories")
    outputs = llm.chat(conversations, sampling_params=sp, use_tqdm=True)

    n_ok = 0; n_bad = 0
    out_path = out_dir / f"self_traj_{args.model_name}.jsonl"
    with out_path.open("w") as f:
        for s, out in zip(valid, outputs):
            raw = out.outputs[0].text.strip()
            bm = BOXED_RE.search(raw)
            if not bm:
                n_bad += 1; continue
            a_text = bm.group(1).strip()
            if len(a_text) < 1:
                n_bad += 1; continue
            boxed_start = bm.start()

            rec = {
                "id": s["id"], "image_path": s["image_path"],
                "question": s["question"], "gold": s["gold"],
                "category": next((f for f in FAMILIES if s["id"].startswith(f)), ""),
                "prompt_format": args.prompt_format,
                "a_self": a_text,
                "raw_output": raw,
            }

            if args.prompt_format == "think_only":
                # Try <think>...</think> tag first; fallback to text before \boxed
                tm = THINK_RE.search(raw)
                if tm:
                    t_text = tm.group(1).strip()
                else:
                    t_text = raw[:boxed_start].strip()
                if len(t_text) < 10:
                    n_bad += 1; continue
                rec["t_self"] = t_text
                cm = CONF_RE.search(raw)
                if cm:
                    try: rec["c_self"] = int(cm.group(1))
                    except ValueError: pass
            else:  # think_split
                # VL-Cal may or may not wrap in <think>; search vision/reasoning anywhere
                vm = VISION_RE.search(raw)
                rm_ = REASONING_RE.search(raw)
                if not (vm and rm_):
                    n_bad += 1; continue
                v_text = vm.group(1).strip()
                r_text = rm_.group(1).strip()
                if len(v_text) < 10 or len(r_text) < 10:
                    n_bad += 1; continue
                rec["v_self"] = v_text
                rec["r_self"] = r_text
                am = ANALYSIS_RE.search(raw)
                if am: rec["analysis_self"] = am.group(1).strip()
                vc = VIS_CONF_RE.search(raw); rc = REAS_CONF_RE.search(raw)
                if vc:
                    try: rec["vc_self"] = int(vc.group(1))
                    except ValueError: pass
                if rc:
                    try: rec["rc_self"] = int(rc.group(1))
                    except ValueError: pass

            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_ok += 1
    print(f"[gen] DONE ok={n_ok} skipped={n_bad} → {out_path}")


if __name__ == "__main__":
    main()
