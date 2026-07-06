"""Plot JSD and Δμ as a function of mask ratio.

Reads token_masking_ratio_{model}.json (after sharding+merge) and produces
2 line plots:
  - JSD(mask_ratio)  with shaded ±1 std
  - Δμ(mask_ratio)   with shaded ±1 std
4 lines per panel: qwen3_vl_4b × {deletion, attn_ablate}
                  vlcal_4b × {deletion, attn_ablate}
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DIR = Path("/home/irteam/js/to_the_tracecal/results/task3_full_ratio")
FIG_DIR = Path("/home/irteam/js/to_the_tracecal/figures/task3_full_ratio")
FIG_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [
    ("qwen3_vl_4b", "Qwen3-VL-4B (think)"),
    ("vlcal_4b",    "VL-Cal-4B (vision+reasoning, holistic)"),
]
METHODS = ["deletion", "attn_ablate"]
METHOD_LABELS = {"deletion": "Deletion", "attn_ablate": "Attn ablation"}
RATIOS = [0.0, 0.25, 0.50, 0.75, 1.0]
RATIO_KEYS = [f"{r:.2f}" for r in RATIOS]

COLORS = {
    ("qwen3_vl_4b", "deletion"):     "#888888",
    ("qwen3_vl_4b", "attn_ablate"):  "#444444",
    ("vlcal_4b",    "deletion"):     "#4c8fcf",
    ("vlcal_4b",    "attn_ablate"):  "#d62728",
}
LINESTYLES = {"deletion": "-", "attn_ablate": "--"}
JSD_THRESHOLD = 0.1


def aggregate(records, method, metric):
    """Return (mean[ratios], std[ratios], n)."""
    means, stds = [], []
    n = 0
    for rk in RATIO_KEYS:
        vals = []
        for rec in records:
            item = rec["ablations"].get(method, {}).get(rk)
            if item is None:
                continue
            vals.append(item[metric])
        arr = np.array(vals, dtype=float) if vals else np.array([0.0])
        means.append(float(arr.mean()))
        stds.append(float(arr.std()))
        n = max(n, len(vals))
    return np.array(means), np.array(stds), n


def plot_metric(metric: str, ylabel: str, title: str, out_path: Path,
                show_threshold: bool = False, allow_negative: bool = False,
                ylim: tuple | None = None, legend_outside: bool = False):
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    x = np.array(RATIOS) * 100

    for mkey, mlbl in MODELS:
        try:
            records = json.load(open(DIR / f"token_masking_ratio_{mkey}.json"))
        except FileNotFoundError:
            print(f"[skip] {mkey} (records not found)")
            continue
        for method in METHODS:
            mean, std, n = aggregate(records, method, metric)
            color = COLORS[(mkey, method)]
            ls = LINESTYLES[method]
            label = f"{mlbl} — {METHOD_LABELS[method]} (n={n})"
            ax.plot(x, mean, marker="o", linewidth=2.2, color=color, linestyle=ls, label=label)
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.12, linewidth=0)

    if show_threshold:
        ax.axhline(JSD_THRESHOLD, color="black", lw=1.0, linestyle=":", alpha=0.7,
                   label=f"JSD={JSD_THRESHOLD} (trajectory-independent)")
    if allow_negative:
        ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("Mask ratio (% of region tokens ablated)", fontsize=13)
    ax.set_ylabel(ylabel, fontsize=13)
    ax.set_title(title, fontsize=12, pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(r * 100)}%" for r in RATIOS], fontsize=12)
    ax.tick_params(axis="y", labelsize=12)
    ax.grid(True, alpha=0.3)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if legend_outside:
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                  frameon=True, borderaxespad=0.0)
    else:
        ax.legend(fontsize=8, loc="best", frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=170, bbox_inches="tight", pad_inches=0.25)
    plt.close()
    print(f"saved: {out_path}")


def main():
    plot_metric(
        metric="jsd_from_original",
        ylabel="Mean JSD( P_original  ||  P_ablated )",
        title="Token masking ratio sweep — JSD vs mask ratio",
        out_path=FIG_DIR / "ratio_sweep_jsd.png",
        show_threshold=True,
    )
    plot_metric(
        metric="delta_mu",
        ylabel="Mean Δμ  (μ(P_ablated) − μ(P_original))",
        title="Token masking ratio sweep — confidence shift Δμ vs mask ratio",
        out_path=FIG_DIR / "ratio_sweep_dmu.png",
        allow_negative=True,
    )
    plot_metric(
        metric="mu",
        ylabel="Mean confidence  μ = E[c | mask ratio]",
        title="Change of expected confidence with token masking ratio",
        out_path=FIG_DIR / "ratio_sweep_mu.png",
        ylim=(0.0, 1.0),
        legend_outside=True,
    )


if __name__ == "__main__":
    main()
