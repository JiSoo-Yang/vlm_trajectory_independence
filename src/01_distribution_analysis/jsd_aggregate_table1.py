"""Aggregate PGS_vis / PGS_reas / PGS_ans for 3 models.

PGS (per method.md §2): E_q[JSD(P_M(C|good) ‖ P_M(C|bad))]
- For vision_only axis: pair (correct, contradictory) on jsd_vis
- For reasoning_only axis: pair (correct, contradictory) on jsd_reas
- For answer_only axis: pair (pred, gold) or (pred, cand_X) — mean across all such pairs

Supports filtering by dataset for fair cross-model comparison.
"""
from __future__ import annotations
import json
import glob
import statistics as stats
from pathlib import Path

BASE_DIR = Path("/home/irteam/js/results/process_grounding/reasoning_jsd")

# Three models. vlcal_8b is split: mathvision-only (existing) + non-mathvision (running).
# Aggregate by combining BOTH for full coverage.
MODELS = [
    ("qwen3_vl_4b", "base", ["qwen3_vl_4b"]),
    ("vlcal_4b", "vlcal", ["vlcal_4b"]),
    ("vlcal_8b", "vlcal", ["vlcal_8b", "vlcal_8b_full"]),  # combine mathvision + rest
    ("stage1", "vlcal", ["stage1"]),
]
AXES = ["vision_only", "reasoning_only", "answer_only"]


def load_axis(model_aliases, axis, filter_dataset=None):
    rows = []
    for alias in model_aliases:
        # Try sharded first, then non-sharded
        files = sorted(BASE_DIR.glob(f"{alias}_reasoning_jsd_{axis}.shard*of*.jsonl"))
        if not files:
            single = BASE_DIR / f"{alias}_reasoning_jsd_{axis}.jsonl"
            if single.exists():
                files = [single]
        for fp in files:
            for line in fp.open():
                if line.strip():
                    r = json.loads(line)
                    if filter_dataset and r.get("dataset") != filter_dataset:
                        continue
                    rows.append(r)
    return rows


def extract_pair_jsd(rec, type_pair, score_key):
    """Find pairwise entry whose (type_i, type_j) matches the given pair (unordered).
    Returns score under key (e.g. 'jsd_vis' or 'jsd_reas' or 'jsd_total')."""
    pair_set = set(type_pair)
    for entry in rec.get("pairwise_jsd", []):
        if {entry.get("type_i"), entry.get("type_j")} == pair_set:
            v = entry.get(score_key)
            if v is None:
                # Fallback for base models with only jsd_total
                v = entry.get("jsd_total")
            return v
    return None


def extract_answer_jsd(rec, model_kind):
    """For answer_only, use the first non-degenerate (pred, gold) pair or mean
    of all pairwise comparisons in the record."""
    vals_vis = []
    vals_reas = []
    vals_total = []
    for e in rec.get("pairwise_jsd", []):
        if e.get("jsd_vis") is not None:
            vals_vis.append(e["jsd_vis"])
        if e.get("jsd_reas") is not None:
            vals_reas.append(e["jsd_reas"])
        if e.get("jsd_total") is not None:
            vals_total.append(e["jsd_total"])
    if vals_vis and vals_reas:
        # vlcal: mean of (mean vis, mean reas) across all answer pairs
        return (stats.mean(vals_vis) + stats.mean(vals_reas)) / 2
    if vals_total:
        return stats.mean(vals_total)
    return None


def compute_pgs(model_aliases, model_kind, filter_dataset=None):
    out = {}
    # PGS_vis: vision_only axis, correct__contradictory pair, jsd_vis (or jsd_total for base)
    for axis, score_key in [("vision_only", "jsd_vis"), ("reasoning_only", "jsd_reas")]:
        rows = load_axis(model_aliases, axis, filter_dataset)
        ws = []
        for r in rows:
            v = extract_pair_jsd(r, ("correct", "contradictory"), score_key)
            if v is not None:
                ws.append(v)
        if ws:
            mean_jsd = stats.mean(ws)
            nzr = sum(1 for x in ws if x <= 0.1) / len(ws)
            out[axis] = {"mean_jsd": mean_jsd, "nzr": nzr, "n": len(ws)}
    # PGS_ans: answer_only axis, mean across all answer-perturbation pairs
    rows = load_axis(model_aliases, "answer_only", filter_dataset)
    ws = []
    for r in rows:
        v = extract_answer_jsd(r, model_kind)
        if v is not None:
            ws.append(v)
    if ws:
        out["answer_only"] = {"mean_jsd": stats.mean(ws),
                              "nzr": sum(1 for x in ws if x <= 0.1) / len(ws),
                              "n": len(ws)}
    return out


def report_table(scope_label, filter_dataset=None):
    print(f"\n{'='*80}")
    print(f"Scope: {scope_label}" + (f" (filter dataset={filter_dataset})" if filter_dataset else ""))
    print("="*80)
    results = {}
    for model_name, model_kind, aliases in MODELS:
        results[model_name] = compute_pgs(aliases, model_kind, filter_dataset)

    print(f"\n{'PGS (mean JSD between correct ↔ contradictory) — higher = more process-grounded'}")
    print(f"{'model':<14} {'PGS_vis':<12} {'PGS_reas':<12} {'PGS_ans':<12} {'n_vis/reas/ans'}")
    print("-" * 80)
    for model_name, _, _ in MODELS:
        r = results.get(model_name, {})
        pv = r.get("vision_only", {})
        pr = r.get("reasoning_only", {})
        pa = r.get("answer_only", {})
        print(f"{model_name:<14} "
              f"{pv.get('mean_jsd', 0):<12.4f} "
              f"{pr.get('mean_jsd', 0):<12.4f} "
              f"{pa.get('mean_jsd', 0):<12.4f} "
              f"{pv.get('n','-')}/{pr.get('n','-')}/{pa.get('n','-')}")

    print(f"\nNZR @0.1 (Near-Zero Ratio — lower = more sensitive to perturbation)")
    print(f"{'model':<14} {'NZR_vis':<12} {'NZR_reas':<12} {'NZR_ans':<12}")
    print("-" * 80)
    for model_name, _, _ in MODELS:
        r = results.get(model_name, {})
        pv = r.get("vision_only", {})
        pr = r.get("reasoning_only", {})
        pa = r.get("answer_only", {})
        print(f"{model_name:<14} "
              f"{pv.get('nzr', 0):<12.4f} "
              f"{pr.get('nzr', 0):<12.4f} "
              f"{pa.get('nzr', 0):<12.4f}")


def main():
    # Full 4-dataset overall
    report_table("Overall (all 4 datasets, n=5745)")
    # Per-dataset breakdown
    for ds in ["MathVista", "DynaMath", "MathVerse", "MathVision"]:
        report_table(ds, filter_dataset=ds)


if __name__ == "__main__":
    main()
