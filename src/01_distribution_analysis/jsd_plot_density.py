#!/usr/bin/env python
"""Draw ADVICE-style Part A dataset-wise JSD density plots.

The plot shows probability-density curves of Jensen-Shannon Divergence values,
a vertical threshold line tau, and legend entries with P(JSD <= tau).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np


DEFAULT_OUT_DIR = Path("/home/irteam/js/results/traj_grounding/reasoning_jsd")


DATASET_ORDER = ["MathVista", "DynaMath", "MathVerse", "MathVision"]
DATASET_STYLE = {
    "MathVista": "#1f77b4",
    "DynaMath": "#ff7f0e",
    "MathVerse": "#2ca02c",
    "MathVision": "#9467bd",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--output", default=None)
    p.add_argument("--process_variation", default="full", choices=["full", "vision_only", "reasoning_only", "answer_only"])
    p.add_argument("--threshold", type=float, default=0.1)
    p.add_argument("--x_max", type=float, default=0.7)
    p.add_argument("--bins", type=int, default=80)
    p.add_argument("--fig_width", type=float, default=9.0)
    p.add_argument("--fig_height", type=float, default=3.4)
    return p.parse_args()


def read_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def infer_dataset(row: dict) -> str:
    raw = str(row.get("dataset") or row.get("category") or row.get("id") or "").lower()
    if "mathvista" in raw:
        return "MathVista"
    if "dynamath" in raw:
        return "DynaMath"
    if "mathverse" in raw:
        return "MathVerse"
    if "mathvision" in raw:
        return "MathVision"
    return str(row.get("dataset") or row.get("category") or "Unknown")


def empty_dataset_series() -> Dict[str, List[float]]:
    return {name: [] for name in DATASET_ORDER}


def variation_suffix(process_variation: str) -> str:
    return "" if process_variation == "full" else f"_{process_variation}"


def collect_base_series(input_dir: Path, original_only: bool, process_variation: str) -> Dict[str, List[float]]:
    out = empty_dataset_series()

    for row in read_jsonl(input_dir / f"qwen3_vl_4b_reasoning_jsd{variation_suffix(process_variation)}.jsonl"):
        dataset = infer_dataset(row)
        for pair in row.get("pairwise_jsd", []):
            if original_only and pair.get("type_i") != "original" and pair.get("type_j") != "original":
                continue
            if pair.get("jsd_total") is not None:
                out.setdefault(dataset, []).append(float(pair["jsd_total"]))
    return out


def collect_vlcal_series(input_dir: Path, original_only: bool, process_variation: str) -> Dict[str, List[float]]:
    out = empty_dataset_series()
    for row in read_jsonl(input_dir / f"vlcal_4b_reasoning_jsd{variation_suffix(process_variation)}.jsonl"):
        dataset = infer_dataset(row)
        for pair in row.get("pairwise_jsd", []):
            if original_only and pair.get("type_i") != "original" and pair.get("type_j") != "original":
                continue
            vals = []
            if pair.get("jsd_vis") is not None:
                vals.append(float(pair["jsd_vis"]))
            if pair.get("jsd_reas") is not None:
                vals.append(float(pair["jsd_reas"]))
            if vals:
                # One line per dataset: pool VL-Cal's two calibrated confidence
                # channels by averaging their process-conditioned JSD per pair.
                out.setdefault(dataset, []).append(float(np.mean(vals)))

    return out


def density_curve(values: Iterable[float], x_grid: np.ndarray, bins: int, x_max: float) -> np.ndarray:
    vals = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    vals = vals[(vals >= 0.0) & (vals <= x_max)]
    if len(vals) == 0:
        return np.zeros_like(x_grid)

    try:
        from scipy.stats import gaussian_kde

        if len(vals) >= 2 and np.std(vals) > 1e-12:
            kde = gaussian_kde(vals)
            y = kde(x_grid)
        else:
            center = float(vals[0])
            width = max(x_max / 80.0, 1e-3)
            y = np.exp(-0.5 * ((x_grid - center) / width) ** 2) / (width * np.sqrt(2 * np.pi))
    except Exception:
        hist, edges = np.histogram(vals, bins=bins, range=(0, x_max), density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        y = np.interp(x_grid, centers, hist, left=0.0, right=0.0)
        kernel_x = np.linspace(-3, 3, 13)
        kernel = np.exp(-0.5 * kernel_x**2)
        kernel = kernel / kernel.sum()
        y = np.convolve(y, kernel, mode="same")
    return y


def pct_near_zero(values: List[float], threshold: float) -> float:
    vals = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if len(vals) == 0:
        return float("nan")
    return float(np.mean(vals <= threshold) * 100.0)


def draw_panel(ax, title: str, series: Dict[str, List[float]], threshold: float, x_max: float, bins: int) -> None:
    x_grid = np.linspace(0.0, x_max, 500)
    names = [name for name in DATASET_ORDER if series.get(name)] + [
        name for name in sorted(series) if name not in DATASET_ORDER and series.get(name)
    ]
    for name in names:
        values = series[name]
        if not values:
            continue
        y = density_curve(values, x_grid, bins, x_max)
        pct = pct_near_zero(values, threshold)
        label = f"{name}: {pct:.1f}%"
        color = DATASET_STYLE.get(name)
        ax.plot(x_grid, y, linewidth=2.0, color=color, label=label)

    ax.axvline(threshold, color="#8c8c8c", linestyle="--", linewidth=1.2)
    ylim = ax.get_ylim()
    ax.text(
        threshold + 0.01 * x_max,
        ylim[1] * 0.93,
        r"$\tau=0.1$" if abs(threshold - 0.1) < 1e-12 else rf"$\tau={threshold:g}$",
        color="#8c8c8c",
        fontsize=12,
        va="top",
    )
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Jensen-Shannon Divergence", fontsize=15)
    ax.set_ylabel("Probability Density", fontsize=15)
    ax.grid(True, color="#e8e8e8", linewidth=0.8, alpha=0.8)
    ax.set_xlim(0, x_max)
    ax.legend(title=r"P(JSD $\leq \tau$)", fontsize=12, title_fontsize=12, frameon=True)


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    fig_dir = input_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    suffix = variation_suffix(args.process_variation)
    output = Path(args.output) if args.output else fig_dir / f"partA_jsd_density{suffix}.png"

    import matplotlib.pyplot as plt

    base_series = collect_base_series(input_dir, original_only=False, process_variation=args.process_variation)
    vlcal_series = collect_vlcal_series(input_dir, original_only=False, process_variation=args.process_variation)

    fig, axes = plt.subplots(1, 2, figsize=(args.fig_width, args.fig_height), sharey=False)
    title_suffix = "" if args.process_variation == "full" else f" ({args.process_variation.replace('_', ' ')})"
    draw_panel(axes[0], f"Base Model: Qwen3-VL-4B{title_suffix}", base_series, args.threshold, args.x_max, args.bins)
    draw_panel(axes[1], f"VL-Cal-4B{title_suffix}", vlcal_series, args.threshold, args.x_max, args.bins)
    fig.tight_layout()
    fig.subplots_adjust(wspace=0.17)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"[plot] saved {output}")


if __name__ == "__main__":
    main()
