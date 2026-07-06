# Trajectory-Independence of Verbalized Confidence in Vision-Language Models

Analysis code for the paper "비전-언어 모델에서 언어화된 신뢰도의 Trajectory-Independence 분석" (Trajectory-Independence of Verbalized Confidence in Vision-Language Models)

We ask whether a VLM's **verbalized confidence** actually depends on its **reasoning trajectory** `τ = (vision, reasoning, answer)`. Across four experiments we show it does not — and that trajectory-quality information is **encoded in hidden states but not used** when confidence is generated ("encoded-but-unused").

Target models:
- **Qwen3-VL-4B** — base VLM, single holistic confidence `c ∈ {0,…,10}`.
- **VL-Calibration-4B** — fine-tuned to decouple `c_vis`, `c_reas`, combined via harmonic mean.

Benchmarks: MathVista · DynaMath · MathVerse · MathVision (5,745 samples total).

## Repository layout

```
src/
├── 01_distribution_analysis/           §3.2  Confidence Distribution Analysis (JSD) → Table 1
│   ├── jsd_analysis.py                  # build 5 variations/component, per-sample JSD + NZR (entry)
│   ├── jsd_gen_answer_candidates.py     # sample wrong-answer candidates (answer axis)
│   ├── jsd_plot_density.py              # KDE density figures
│   ├── jsd_aggregate_table1.py          # assemble Table 1 (mean JSD + NZR@0.1, per dataset)
│   └── run_jsd_analysis.sh              # 4-GPU driver (base + VL-Cal, all axes)
│
├── 02_token_masking/                   §3.3  Token Masking Analysis → Table 2
│   ├── masking_gen_trajectories.py      # vLLM self-generation of trajectories (input)
│   ├── masking_lib.py                   # prompts + region mapping (imported module)
│   ├── masking_sweep.py                 # attn-ablation sweep @ 0/25/50/75/100% (entry)
│   ├── masking_merge_shards.py          # merge shard outputs
│   ├── masking_plot.py                  # Table 2 numbers (μ, Δμ) + μ/Δμ-vs-ratio figures
│   └── run_masking_gen_trajectories.sh  # self-gen driver (GPU 4-7)
│
├── 03_linear_probing/                  §3.4  Linear Probing → Table 3 (probe accuracy)
│   └── linear_probing.py                # extract → merge → evaluate (5-fold RidgeClassifier)
│
└── 04_activation_patching/             §3.4  Activation Patching → Table 3 (patch recovery)
    ├── activation_patching.py           # clean/corrupt/patched forward, recovery (entry)
    ├── activation_patching_aggregate.py # merge shards, recovery %, Wilcoxon significance
    ├── activation_patching_plot.py      # Layer × PatchTarget Δconfidence heatmaps
    └── run_activation_patching.sh       # 4-GPU driver + aggregation
```

## Experiment → paper table map

| Experiment | Section | Output | Entry point |
|---|---|---|---|
| Confidence distribution (JSD / NZR) | §3.2 | Table 1 | `01_distribution_analysis/run_jsd_analysis.sh` → `jsd_aggregate_table1.py` |
| Token masking (attn-ablation sweep) | §3.3 | Table 2 | `02_token_masking/masking_sweep.py` → `masking_plot.py` |
| Linear probing | §3.4 | Table 3 (Probe Acc) | `03_linear_probing/linear_probing.py {extract,merge,evaluate}` |
| Activation patching | §3.4 | Table 3 (Patch Recovery) | `04_activation_patching/run_activation_patching.sh` |

## Requirements

Python 3.10+, with:

```
torch  transformers  vllm  numpy  scipy  scikit-learn  matplotlib  pillow  tqdm
```

A single environment with the packages above is sufficient (verified on `transformers==4.57.6`, which provides `Qwen3VLForConditionalGeneration` / `AutoModelForImageTextToText`). `vllm` is only needed for the trajectory/answer-candidate generation steps (`masking_gen_trajectories.py`, `jsd_gen_answer_candidates.py`); the analysis, probing, and patching steps do not import it. Each shell driver takes `PYBIN`/`PY` as an overridable env var (defaults to `python`).

## Inputs (not bundled)

The scripts consume model weights and pre-generated trajectory data by **absolute path** (edit the env vars / CLI args at the top of each driver). They are not included in this repository:

- **Model weights**: `Qwen3-VL-4B-Instruct`, `VL-Calibration-4B`.
- **PGS-Bench trajectories** (probing + patching): `pgs_bench_all.jsonl` — good / vision-bad / reasoning-bad / answer-bad quadruplets.
- **Grounding-eval trajectories** (distribution analysis): `condition_A_image_only/{conf_prompt,vlcal_4b}.jsonl` + `samples.jsonl` metadata.
- **Self-trajectories** (token masking): produced by `masking_gen_trajectories.py`.

Outputs (per-sample JSONL, summary CSV/JSON, and figures) are written under each group's `results/` directory as configured in the drivers.

## Notes

- All heavy scripts support multi-GPU sharding via `--shard rank/world` (or `rank/world` in the shells); shard outputs are merged by the corresponding `*_merge_*` / `aggregate_*` script.
- Paths to model weights and data in the shell drivers reflect the original experiment environment; adjust `ROOT`/`SCRIPT`/`--model_path`/`--bench_jsonl` for your setup.
