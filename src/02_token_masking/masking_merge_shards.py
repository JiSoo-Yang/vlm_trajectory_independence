"""Concatenate per-shard ratio-sweep records into a single combined JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--world", type=int, default=4)
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    all_records = []
    for r in range(args.world):
        path = in_dir / f"token_masking_ratio_{args.model_name}_shard{r}of{args.world}.json"
        with open(path) as f:
            all_records.extend(json.load(f))
    out = in_dir / f"token_masking_ratio_{args.model_name}.json"
    with open(out, "w") as f:
        json.dump(all_records, f, indent=2)
    print(f"[merge-ratio] {args.model_name}: {len(all_records)} samples -> {out}")


if __name__ == "__main__":
    main()
