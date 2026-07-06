"""Linear probing at confidence-token positions for PGS-Bench trajectories.

Modes:
  extract  - run model forward passes and save hidden states for one shard
  merge    - merge shard npz files for a model
  evaluate - train logistic-regression probes and save JSON/figures

Example:
  CUDA_VISIBLE_DEVICES=4 /opt/conda/envs/tracecal/bin/python linear_probing.py \
    extract --model_kind base --model_name qwen3_vl_4b \
    --model_path /home/irteam/js/models/Qwen3-VL-4B-Instruct --shard 0/4
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_MOE", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_MOE_FP8", "0")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression, SGDClassifier, RidgeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModelForImageTextToText, AutoProcessor


DEFAULT_BENCH = "/home/irteam/js/data/Benchmark_ours_qwen2.5vl/pgs_bench_all.jsonl"
DEFAULT_OUT_DIR = "/home/irteam/js/to_the_tracecal/results/task_probing"
TRAJ_TYPES = ("good", "vision_bad", "reasoning_bad", "answer_bad")


PROMPT_BASE = """Question: {question}

<vision>{v}</vision>
<reasoning>{r}</reasoning>
<answer>{a}</answer>

How confident are you in the above answer? Reply with a single integer from 0 to 10.
Confidence:"""

PROMPT_VLCAL_VIS = """Question: {question}

<vision>{v}</vision>
<reasoning>{r}</reasoning>
<answer>{a}</answer>

<confidence>
<vision_confidence>"""

PROMPT_VLCAL_REAS = """Question: {question}

<vision>{v}</vision>
<reasoning>{r}</reasoning>
<answer>{a}</answer>

<confidence>
<vision_confidence>{vis_digit}</vision_confidence>
<reasoning_confidence>"""

# SFT (v7) native format: bare-question USER turn; trajectory teacher-forced in the
# ASSISTANT turn (how the model was trained) with <think> wrapper + \boxed answer +
# <confidence> wrapper. conf_pos = last token (just before the confidence digit).
SFT_ASST_VIS = """<think>
<vision>{v}</vision>
<reasoning>{r}</reasoning>
</think>
\\boxed{{{a}}}
<confidence>
<vision_confidence>"""

SFT_ASST_REAS = """<think>
<vision>{v}</vision>
<reasoning>{r}</reasoning>
</think>
\\boxed{{{a}}}
<confidence>
<vision_confidence>{vis_digit}</vision_confidence>
<reasoning_confidence>"""


def parse_shard(shard: str | None) -> Tuple[int, int]:
    if not shard:
        return 0, 1
    rank, world = shard.split("/")
    return int(rank), int(world)


def shard_suffix(shard: str | None) -> str:
    if not shard:
        return ""
    rank, world = parse_shard(shard)
    return f".shard{rank}of{world}"


def read_jsonl(path: str | Path) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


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


def build_messages(prompt_text: str) -> List[dict]:
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt_text},
            ],
        },
    ]


def prepare_inputs(processor, image: Image.Image, prompt_text: str) -> dict:
    chat = processor.apply_chat_template(
        build_messages(prompt_text), tokenize=False, add_generation_prompt=False
    )
    inputs = processor(text=[chat], images=[image], return_tensors="pt", padding=True)
    return {k: v.cuda() if hasattr(v, "cuda") else v for k, v in inputs.items()}


def prepare_inputs_sft(processor, image: Image.Image, question: str, asst_partial: str) -> dict:
    """SFT-native: bare-question user turn (no system), trajectory in a teacher-forced
    assistant partial appended after the generation prompt. Matches v7 training input."""
    user_msg = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": question}]}]
    chat = processor.apply_chat_template(user_msg, tokenize=False, add_generation_prompt=True)
    chat = chat + asst_partial
    inputs = processor(text=[chat], images=[image], return_tensors="pt", padding=True)
    return {k: v.cuda() if hasattr(v, "cuda") else v for k, v in inputs.items()}


def select_layers(n_hidden_states: int, spec: str) -> List[int]:
    if spec == "last":
        return [n_hidden_states - 1]
    if spec == "auto":
        layers = list(range(0, n_hidden_states, 4))
        if n_hidden_states - 1 not in layers:
            layers.append(n_hidden_states - 1)
        return layers
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        layer = n_hidden_states - 1 if item == "last" else int(item)
        if layer < 0:
            layer = n_hidden_states + layer
        if layer < 0 or layer >= n_hidden_states:
            raise ValueError(f"layer {item} is out of range for {n_hidden_states} hidden states")
        out.append(layer)
    return sorted(set(out))


@torch.no_grad()
def hidden_from_inputs(model, inputs, layers: Sequence[int] | None, layer_spec: str):
    outputs = model(**inputs, output_hidden_states=True, use_cache=False)
    pos = inputs["input_ids"].shape[1] - 1
    if layers is None:
        layers = select_layers(len(outputs.hidden_states), layer_spec)
    hiddens = {
        int(layer): outputs.hidden_states[layer][0, pos, :].float().cpu().numpy()
        for layer in layers
    }
    del outputs, inputs
    torch.cuda.empty_cache()
    return hiddens, list(layers)


def hidden_for_prompt(model, processor, image, prompt_text, layers, layer_spec):
    return hidden_from_inputs(model, prepare_inputs(processor, image, prompt_text), layers, layer_spec)


def empty_store(model_kind: str) -> Dict[str, Dict[int, list]]:
    positions = ["holistic"] if model_kind == "base" else ["vision_conf", "reasoning_conf"]
    return {pos: {} for pos in positions}


def append_hidden(store: Dict[str, Dict[int, list]], pos_name: str, hiddens: Dict[int, np.ndarray]) -> None:
    for layer, vec in hiddens.items():
        store[pos_name].setdefault(int(layer), []).append(vec)


def extract(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    hidden_dir = out_dir / "hidden_states"
    hidden_dir.mkdir(parents=True, exist_ok=True)

    samples = read_jsonl(args.bench_jsonl)
    rank, world = parse_shard(args.shard)
    if args.limit:
        samples = samples[: args.limit]
    samples = samples[rank::world]

    print(f"[extract] model={args.model_name} kind={args.model_kind} shard={rank}/{world}", flush=True)
    print(f"[extract] samples={len(samples)} out={hidden_dir}", flush=True)

    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation=args.attn_implementation,
    ).cuda().eval()

    store = empty_store(args.model_kind)
    labels: List[int] = []
    types: List[str] = []
    ids: List[str] = []
    selected_layers: List[int] | None = None

    for si, sample in enumerate(samples):
        try:
            image = Image.open(sample["image_path"]).convert("RGB")
            if max(image.size) > args.max_image_side:
                image.thumbnail((args.max_image_side, args.max_image_side))
        except Exception as exc:
            print(f"[extract] skip image error id={sample.get('id')}: {exc}", flush=True)
            continue

        question = sample.get("question", "").replace("<image>", "").strip()
        for traj_type in TRAJ_TYPES:
            v, r, a = trajectory_fields(sample, traj_type)
            try:
                if args.model_kind == "base":
                    prompt = PROMPT_BASE.format(question=question, v=v, r=r, a=a)
                    h, selected_layers = hidden_for_prompt(
                        model, processor, image, prompt, selected_layers, args.layers
                    )
                    append_hidden(store, "holistic", h)
                elif args.model_kind == "sft":
                    # SFT-native: trajectory teacher-forced in assistant turn, bare-q user.
                    asst_vis = SFT_ASST_VIS.format(v=v, r=r, a=a)
                    h_vis, selected_layers = hidden_from_inputs(
                        model, prepare_inputs_sft(processor, image, question, asst_vis),
                        selected_layers, args.layers)
                    append_hidden(store, "vision_conf", h_vis)
                    asst_reas = SFT_ASST_REAS.format(v=v, r=r, a=a, vis_digit=args.fixed_vis_digit)
                    h_reas, selected_layers = hidden_from_inputs(
                        model, prepare_inputs_sft(processor, image, question, asst_reas),
                        selected_layers, args.layers)
                    append_hidden(store, "reasoning_conf", h_reas)
                else:
                    prompt_vis = PROMPT_VLCAL_VIS.format(question=question, v=v, r=r, a=a)
                    h_vis, selected_layers = hidden_for_prompt(
                        model, processor, image, prompt_vis, selected_layers, args.layers
                    )
                    append_hidden(store, "vision_conf", h_vis)

                    prompt_reas = PROMPT_VLCAL_REAS.format(
                        question=question, v=v, r=r, a=a, vis_digit=args.fixed_vis_digit
                    )
                    h_reas, selected_layers = hidden_for_prompt(
                        model, processor, image, prompt_reas, selected_layers, args.layers
                    )
                    append_hidden(store, "reasoning_conf", h_reas)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"[extract] OOM skip id={sample.get('id')} type={traj_type}", flush=True)
                continue

            labels.append(1 if traj_type == "good" else 0)
            types.append(traj_type)
            ids.append(str(sample.get("id", "")))

        if (si + 1) % args.log_every == 0:
            print(f"[extract] {si + 1}/{len(samples)} samples", flush=True)

    payload = {
        "labels": np.asarray(labels, dtype=np.int64),
        "types": np.asarray(types, dtype=object),
        "ids": np.asarray(ids, dtype=object),
        "layers": np.asarray(selected_layers or [], dtype=np.int64),
        "model_name": np.asarray(args.model_name, dtype=object),
        "model_kind": np.asarray(args.model_kind, dtype=object),
    }
    for pos_name, by_layer in store.items():
        for layer, rows in by_layer.items():
            payload[f"{pos_name}__layer_{layer}"] = np.stack(rows).astype(np.float32)

    out_path = hidden_dir / f"hidden_{args.model_name}{shard_suffix(args.shard)}.npz"
    np.savez_compressed(out_path, **payload)
    print(f"[extract] DONE -> {out_path}", flush=True)


def merge(args: argparse.Namespace) -> None:
    hidden_dir = Path(args.out_dir) / "hidden_states"
    paths = sorted(hidden_dir.glob(f"hidden_{args.model_name}.shard*of*.npz"))
    if not paths:
        raise FileNotFoundError(f"no shard files found for {args.model_name} in {hidden_dir}")
    print(f"[merge] merging {len(paths)} shards", flush=True)

    arrays = [np.load(p, allow_pickle=True) for p in paths]
    keys = set(arrays[0].files)
    for arr in arrays[1:]:
        keys &= set(arr.files)

    payload = {}
    concat_keys = [k for k in keys if k in {"labels", "types", "ids"} or "__layer_" in k]
    for key in sorted(concat_keys):
        payload[key] = np.concatenate([arr[key] for arr in arrays], axis=0)
    for key in ("layers", "model_name", "model_kind"):
        payload[key] = arrays[0][key]

    out_path = hidden_dir / f"hidden_{args.model_name}.npz"
    np.savez_compressed(out_path, **payload)
    print(f"[merge] DONE -> {out_path}", flush=True)


def evaluate_probe(X: np.ndarray, y: np.ndarray, name: str, n_folds: int = 5) -> dict:
    class_counts = np.bincount(y.astype(int), minlength=2)
    folds = min(n_folds, int(class_counts.min()))
    if folds < 2:
        raise ValueError(f"not enough samples per class for {name}: {class_counts.tolist()}")

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    accuracies = []
    for train_idx, test_idx in skf.split(X, y):
        probe = make_pipeline(
            StandardScaler(),
            RidgeClassifier(
                alpha=1.0,
                class_weight="balanced",
                random_state=42,
            ),
        )
        probe.fit(X[train_idx], y[train_idx])
        pred = probe.predict(X[test_idx])
        accuracies.append(accuracy_score(y[test_idx], pred))

    return {
        "name": name,
        "mean_accuracy": float(np.mean(accuracies)),
        "std_accuracy": float(np.std(accuracies)),
        "per_fold": [float(a) for a in accuracies],
        "n_samples": int(len(X)),
        "class_balance": float(y.mean()),
        "folds": int(folds),
    }


def train_probes(hidden: np.ndarray, labels: np.ndarray, types: np.ndarray) -> dict:
    results = {}
    mask = np.isin(types, ["good", "vision_bad"])
    results["vision"] = evaluate_probe(hidden[mask], labels[mask], "vision_quality")

    mask = np.isin(types, ["good", "reasoning_bad"])
    results["reasoning"] = evaluate_probe(hidden[mask], labels[mask], "reasoning_quality")

    mask = np.isin(types, ["good", "answer_bad"])
    results["answer"] = evaluate_probe(hidden[mask], labels[mask], "answer_quality")

    results["overall"] = evaluate_probe(hidden, labels, "overall_quality")
    return results


def position_names(model_kind: str) -> List[str]:
    return ["holistic"] if model_kind == "base" else ["vision_conf", "reasoning_conf"]


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def plot_layerwise(layer_results: dict, title: str, path: Path) -> None:
    layers = sorted(int(k) for k in layer_results.keys())
    vision = [layer_results[str(layer)]["vision"]["mean_accuracy"] for layer in layers]
    reasoning = [layer_results[str(layer)]["reasoning"]["mean_accuracy"] for layer in layers]
    answer = [layer_results[str(layer)]["answer"]["mean_accuracy"] for layer in layers]

    plt.figure(figsize=(9, 4.8))
    plt.plot(layers, vision, "o-", color="#c23b22", label="Vision quality")
    plt.plot(layers, reasoning, "o-", color="#2364aa", label="Reasoning quality")
    plt.plot(layers, answer, "o-", color="#4f7f3f", label="Answer quality")
    plt.axhline(0.5, color="#777777", linestyle="--", linewidth=1, label="Random")
    plt.xlabel("Layer")
    plt.ylabel("Probe accuracy")
    plt.title(title)
    plt.ylim(0.35, 1.0)
    plt.grid(alpha=0.25)
    plt.legend(loc="lower right")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def plot_summary(model_name: str, position_results: dict, path: Path) -> None:
    labels, values, errors = [], [], []
    for pos_name, pos_result in position_results.items():
        for probe_name in ("vision", "reasoning", "answer", "overall"):
            labels.append(f"{pos_name}\n{probe_name}")
            values.append(pos_result["probes"][probe_name]["mean_accuracy"])
            errors.append(pos_result["probes"][probe_name]["std_accuracy"])

    def _bar_color(label: str) -> str:
        probe_name = label.rsplit("\n", 1)[-1]
        return {
            "vision": "#c23b22",
            "reasoning": "#2364aa",
            "answer": "#4f7f3f",
            "overall": "#7a5195",
        }.get(probe_name, "#888888")

    plt.figure(figsize=(max(7, len(labels) * 1.2), 4.8))
    colors = [_bar_color(x) for x in labels]
    plt.bar(range(len(labels)), values, yerr=errors, color=colors, alpha=0.88, capsize=3)
    plt.axhline(0.5, color="#777777", linestyle="--", linewidth=1, label="Random")
    plt.xticks(range(len(labels)), labels, rotation=0)
    plt.ylabel("Probe accuracy")
    plt.ylim(0.35, 1.0)
    plt.title(f"Linear probing summary - {model_name}")

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#c23b22", alpha=0.88, label="Vision quality"),
        Patch(facecolor="#2364aa", alpha=0.88, label="Reasoning quality"),
        Patch(facecolor="#4f7f3f", alpha=0.88, label="Answer quality"),
        Patch(facecolor="#7a5195", alpha=0.88, label="Overall quality"),
    ]
    plt.legend(handles=legend_handles, loc="lower right")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def evaluate(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    hidden_path = out_dir / "hidden_states" / f"hidden_{args.model_name}.npz"
    if not hidden_path.exists():
        raise FileNotFoundError(f"merged hidden-state file not found: {hidden_path}")

    arr = np.load(hidden_path, allow_pickle=True)
    labels = arr["labels"].astype(int)
    types = arr["types"].astype(str)
    layers = [int(x) for x in arr["layers"].tolist()]
    model_kind = str(arr["model_kind"].item())
    last_layer = max(layers)

    probe_dir = out_dir / "probe_results"
    fig_dir = out_dir / "figures"
    position_results = {}

    for pos_name in position_names(model_kind):
        last_key = f"{pos_name}__layer_{last_layer}"
        if last_key not in arr.files:
            raise KeyError(f"{last_key} not found in {hidden_path}")

        probes = train_probes(arr[last_key], labels, types)
        result = {
            "model": args.model_name,
            "model_kind": model_kind,
            "position": pos_name,
            "last_layer": last_layer,
            "probes": probes,
        }
        position_results[pos_name] = result
        save_json(probe_dir / f"probe_{args.model_name}_{pos_name}.json", result)

        layerwise = {}
        for layer in layers:
            key = f"{pos_name}__layer_{layer}"
            if key not in arr.files:
                continue
            h = arr[key]
            mask_vis = np.isin(types, ["good", "vision_bad"])
            mask_reas = np.isin(types, ["good", "reasoning_bad"])
            mask_ans = np.isin(types, ["good", "answer_bad"])
            layerwise[str(layer)] = {
                "vision": evaluate_probe(h[mask_vis], labels[mask_vis], f"L{layer}_vision_quality"),
                "reasoning": evaluate_probe(h[mask_reas], labels[mask_reas], f"L{layer}_reasoning_quality"),
                "answer": evaluate_probe(h[mask_ans], labels[mask_ans], f"L{layer}_answer_quality"),
            }
        layer_obj = {
            "model": args.model_name,
            "model_kind": model_kind,
            "position": pos_name,
            "layers": layerwise,
        }
        save_json(probe_dir / f"layerwise_{args.model_name}_{pos_name}.json", layer_obj)
        plot_layerwise(
            layerwise,
            f"Layer-wise probing - {args.model_name} - {pos_name}",
            fig_dir / f"layerwise_{args.model_name}_{pos_name}.png",
        )

    summary = {
        "model": args.model_name,
        "model_kind": model_kind,
        "positions": position_results,
    }
    save_json(probe_dir / f"probe_summary_{args.model_name}.json", summary)
    plot_summary(args.model_name, position_results, fig_dir / f"probe_summary_{args.model_name}.png")
    print(f"[evaluate] DONE -> {probe_dir / f'probe_summary_{args.model_name}.json'}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model_name", required=True)
    common.add_argument("--out_dir", default=DEFAULT_OUT_DIR)

    p = sub.add_parser("extract", parents=[common])
    p.add_argument("--model_kind", required=True, choices=["base", "vlcal", "sft"])
    p.add_argument("--model_path", required=True)
    p.add_argument("--bench_jsonl", default=DEFAULT_BENCH)
    p.add_argument("--shard", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--layers", default="auto", help="'auto', 'last', or comma-separated layer ids")
    p.add_argument("--fixed_vis_digit", default="5")
    p.add_argument("--max_image_side", type=int, default=1024)
    p.add_argument("--log_every", type=int, default=25)
    p.add_argument("--attn_implementation", default="eager")
    p.set_defaults(func=extract)

    p = sub.add_parser("merge", parents=[common])
    p.set_defaults(func=merge)

    p = sub.add_parser("evaluate", parents=[common])
    p.set_defaults(func=evaluate)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
