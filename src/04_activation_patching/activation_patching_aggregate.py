"""Merge activation patching shard outputs and build final tables/figures."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from activation_patching import plot_heatmaps, save_csv, save_json, summarize_records  # noqa: E402


BASE_PATCH_TARGET_LABELS = {
    "vision_span": "visual_text_span",
    "reasoning_span": "reasoning_text_span",
}


def load_records(out_dir: Path, model_name: str) -> list[dict]:
    paths = sorted((out_dir / "patch_results").glob(f"activation_patch_{model_name}.shard*of*.json"))
    if not paths:
        raise FileNotFoundError(f"no shard outputs found for {model_name} in {out_dir / 'patch_results'}")
    records: list[dict] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as f:
            records.extend(json.load(f))
    return records


def relabel_base_patch_targets(rows: list[dict], records: list[dict]) -> list[dict]:
    """Use clearer display labels for base-model textual subspans.

    Qwen3-VL base prompts do not have native <vision>/<reasoning> sections.
    Those spans are the PGS-Bench visual-description and reasoning-text fields
    inserted inside one <think> block, so the summary/figure labels should say
    that explicitly. Raw records stay unchanged for traceability.
    """
    is_base = any(rec.get("model_kind") == "base" for rec in records)
    if not is_base:
        return rows
    out = []
    for row in rows:
        row = dict(row)
        row["patch_target"] = BASE_PATCH_TARGET_LABELS.get(row["patch_target"], row["patch_target"])
        out.append(row)
    return out


def significance_rows(records: list[dict]) -> list[dict]:
    try:
        from scipy.stats import wilcoxon
    except Exception:
        wilcoxon = None
    groups: dict[tuple[str, str, str, int], list[dict]] = {}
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
        corrupt = np.asarray([x["corrupt"]["expected_conf"] for x in items], dtype=float)
        patched = np.asarray([x["patched"]["expected_conf"] for x in items], dtype=float)
        delta = patched - corrupt
        stat = None
        p_value = None
        if wilcoxon is not None and len(delta) >= 2 and np.any(np.abs(delta) > 1e-12):
            try:
                res = wilcoxon(patched, corrupt, zero_method="wilcox", alternative="two-sided")
                stat = float(res.statistic)
                p_value = float(res.pvalue)
            except Exception:
                pass
        rows.append(
            {
                "analysis_position": analysis_position,
                "patch_case": patch_case,
                "patch_target": patch_target,
                "layer": layer,
                "n_samples": int(len(items)),
                "mean_delta_conf": float(np.mean(delta)) if len(delta) else 0.0,
                "wilcoxon_statistic": stat,
                "wilcoxon_p_value": p_value,
            }
        )
    return rows


def write_spec_named_outputs(out_dir: Path, model_name: str, records: list[dict], rows: list[dict]) -> None:
    patch_dir = out_dir / "patch_results"
    is_vlcal = any(rec.get("model_kind") == "vlcal" for rec in records)
    if not is_vlcal:
        save_json(patch_dir / "base_layerwise_patch.json", {"model": model_name, "rows": rows})
        save_json(
            patch_dir / "base_confpos_patch.json",
            [rec for rec in records if rec["patch_target"] == "conf_pos"],
        )
        save_json(
            patch_dir / "base_span_patch.json",
            [rec for rec in records if rec["patch_target"] != "conf_pos"],
        )
        return

    save_json(
        patch_dir / "vlcal_visconf_patch.json",
        [rec for rec in records if rec["analysis_position"] == "vision_confidence" and rec["patch_target"] == "conf_pos"],
    )
    save_json(
        patch_dir / "vlcal_reasconf_patch.json",
        [rec for rec in records if rec["analysis_position"] == "reasoning_confidence" and rec["patch_target"] == "conf_pos"],
    )
    save_json(
        patch_dir / "vlcal_layerwise_visconf.json",
        {"model": model_name, "rows": [r for r in rows if r["analysis_position"] == "vision_confidence"]},
    )
    save_json(
        patch_dir / "vlcal_layerwise_reasconf.json",
        {"model": model_name, "rows": [r for r in rows if r["analysis_position"] == "reasoning_confidence"]},
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="/home/irteam/js/to_the_tracecal/results/task_activation_patching")
    ap.add_argument("--model_name", action="append", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    all_rows = []
    all_sig_rows = []
    for model_name in args.model_name:
        records = load_records(out_dir, model_name)
        rows = relabel_base_patch_targets(summarize_records(records), records)
        sig_rows = relabel_base_patch_targets(significance_rows(records), records)
        save_json(out_dir / "patch_results" / f"activation_patch_{model_name}.json", records)
        save_json(out_dir / "patch_results" / f"activation_patch_summary_{model_name}.json", {"model": model_name, "rows": rows})
        save_csv(out_dir / "tables" / f"patch_summary_{model_name}.csv", rows)
        save_csv(out_dir / "tables" / f"significance_tests_{model_name}.csv", sig_rows)
        plot_heatmaps(rows, model_name, out_dir)
        write_spec_named_outputs(out_dir, model_name, records, rows)
        for row in rows:
            all_rows.append({"model": model_name, **row})
        for row in sig_rows:
            all_sig_rows.append({"model": model_name, **row})
        print(f"[aggregate] {model_name}: records={len(records)} groups={len(rows)}", flush=True)

    save_csv(out_dir / "tables" / "patch_summary.csv", all_rows)
    save_csv(out_dir / "tables" / "significance_tests.csv", all_sig_rows)
    save_json(out_dir / "patch_results" / "activation_patch_summary_all.json", {"rows": all_rows})
    print(f"[aggregate] DONE -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
