"""Make paper-style activation patching heatmaps.

These figures mimic compact Layer x Head intervention heatmaps, but our
activation patching data is Layer x PatchTarget.  Values are delta_conf_mean
(patched - corrupt), which is more stable than normalized recovery when the
clean-corrupt gap is small.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TARGET_LABELS = {
    "conf_pos": "conf\npos",
    "answer_span": "answer",
    "visual_text_span": "visual\ntext",
    "reasoning_text_span": "reasoning\ntext",
    "vision_span": "vision",
    "reasoning_span": "reasoning",
    "analysis_span": "analysis",
}
TARGET_ORDER = [
    "visual_text_span",
    "reasoning_text_span",
    "vision_span",
    "reasoning_span",
    "analysis_span",
    "answer_span",
    "conf_pos",
]
MODEL_LABELS = {
    "qwen3_vl_4b": "Qwen3-VL-4B",
    "qwen3_vl_8b": "Qwen3-VL-8B",
    "vlcal_4b": "VL-Cal-4B",
    "vlcal_8b": "VL-Cal-8B",
}
POSITION_LABELS = {
    "holistic_confidence": "holistic confidence",
    "vision_confidence": "vision confidence",
    "reasoning_confidence": "reasoning confidence",
}
CASE_LABELS = {
    "good_to_vision_bad": "good -> vision_bad",
    "good_to_reasoning_bad": "good -> reasoning_bad",
    "good_to_answer_bad": "good -> answer_bad",
}


def load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row["layer"] = int(row["layer"])
            row["delta_conf_mean"] = float(row["delta_conf_mean"])
            rows.append(row)
    return rows


def vmax_for(rows: list[dict], model: str, position: str, case: str) -> float:
    vals = [abs(r["delta_conf_mean"]) for r in rows
            if r["model"] == model and r["analysis_position"] == position and r["patch_case"] == case]
    if not vals:
        return 0.1
    # Robust but preserve strong signal. Round up to a friendly tenth.
    v = max(vals)
    return max(0.05, np.ceil(v * 10) / 10)


def plot_one(rows: list[dict], model: str, position: str, case: str, out_path: Path) -> None:
    sub = [r for r in rows if r["model"] == model and r["analysis_position"] == position and r["patch_case"] == case]
    if not sub:
        return
    layers = sorted({r["layer"] for r in sub})
    targets = [t for t in TARGET_ORDER if any(r["patch_target"] == t for r in sub)]
    mat = np.full((len(layers), len(targets)), np.nan)
    for r in sub:
        if r["patch_target"] not in targets:
            continue
        mat[layers.index(r["layer"]), targets.index(r["patch_target"])] = r["delta_conf_mean"]

    vmax = vmax_for(rows, model, position, case)
    fig_w = max(2.7, 0.72 * len(targets) + 1.20)
    fig_h = 3.05
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(mat, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto", interpolation="nearest")

    ax.set_xticks(range(len(targets)))
    ax.set_xticklabels([TARGET_LABELS.get(t, t) for t in targets], fontsize=6.5, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(layers)))
    ax.set_yticklabels(layers, fontsize=8)
    ax.set_ylabel("Layer", fontsize=8.5, weight="bold")
    ax.set_xlabel("Patch target", fontsize=8, labelpad=8)
    ax.tick_params(length=0)

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(targets), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(layers), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)

    title = f"{MODEL_LABELS.get(model, model)}\n{POSITION_LABELS.get(position, position)} | {CASE_LABELS.get(case, case)}"
    ax.set_title(title, fontsize=8.5, pad=6)
    cbar = fig.colorbar(im, ax=ax, fraction=0.055, pad=0.035)
    cbar.set_label("$\\Delta$ confidence", fontsize=8)
    cbar.ax.tick_params(labelsize=7, length=2)
    cbar.outline.set_visible(False)

    fig.subplots_adjust(bottom=0.27, left=0.14, right=0.88, top=0.86)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary_csv", default="/home/irteam/js/to_the_tracecal/results/task_activation_patching/tables/patch_summary.csv")
    ap.add_argument("--out_dir", default="/home/irteam/js/to_the_tracecal/results/task_activation_patching/figures_paper_style")
    args = ap.parse_args()

    rows = load_rows(Path(args.summary_csv))
    out_dir = Path(args.out_dir)
    made = 0
    keys = sorted({(r["model"], r["analysis_position"], r["patch_case"]) for r in rows})
    for model, position, case in keys:
        safe = f"{model}_{position}_{case}_delta_heatmap"
        plot_one(rows, model, position, case, out_dir / f"{safe}.png")
        made += 1
    print(f"[paper-style] wrote {made} heatmaps to {out_dir}")


if __name__ == "__main__":
    main()
