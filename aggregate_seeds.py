"""Aggregate results.csv from several runs (different --random-seed) into mean ± std.

Usage:
    python aggregate_seeds.py outputs/experiment_01_seed* --output outputs/experiment_01_seeds_summary

Writes to --output:
    all_runs.csv         every row of every run, concatenated
    summary_long.csv     mean, std, n_runs per (model, approach, window_seconds) and metric
    summary_table.csv    "mean ± std" strings, one row per (model, approach, window_seconds)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

GROUP_COLS = ["model", "approach", "window_seconds"]
METRICS = [
    "accuracy", "precision", "recall", "f1", "roc_auc", "average_precision",
    "false_positive_rate", "threshold", "training_seconds", "inference_ms_per_event",
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", help="Output directories of the runs (each holds results.csv).")
    p.add_argument("--output", required=True, help="Directory for the summary files.")
    p.add_argument("--decimals", type=int, default=4, help="Decimals in summary_table.csv (default 4).")
    args = p.parse_args()

    frames = []
    for d in args.run_dirs:
        path = Path(d) / "results.csv"
        if not path.exists():
            raise SystemExit(f"Missing {path}")
        frames.append(pd.read_csv(path, sep=None, engine="python").assign(run_dir=str(d)))
    runs = pd.concat(frames, ignore_index=True)

    seeds = sorted(int(s) for s in runs["random_seed"].unique())
    if len(seeds) != len(args.run_dirs):
        raise SystemExit(f"Expected {len(args.run_dirs)} distinct seeds, found {seeds}: duplicate runs?")

    metrics = [m for m in METRICS if m in runs.columns]
    grouped = runs.groupby(GROUP_COLS, dropna=False)[metrics]
    # std uses ddof=1 (sample standard deviation across seeds)
    long = grouped.agg(["mean", "std", "count"])
    long.columns = [f"{m}_{s if s != 'count' else 'n_runs'}" for m, s in long.columns]
    long = long.reset_index()

    incomplete = long[long[f"{metrics[0]}_n_runs"] < len(seeds)]
    if not incomplete.empty:
        print(f"WARNING: {len(incomplete)} configuration(s) are missing in some runs:")
        print(incomplete[GROUP_COLS].to_string(index=False))

    fmt = f"{{:.{args.decimals}f}} ± {{:.{args.decimals}f}}"
    table = long[GROUP_COLS].copy()
    for m in metrics:
        table[m] = [fmt.format(mu, sd) for mu, sd in zip(long[f"{m}_mean"], long[f"{m}_std"])]

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "all_runs.csv", index=False)
    long.to_csv(out / "summary_long.csv", index=False)
    table.to_csv(out / "summary_table.csv", index=False)

    print(f"Seeds: {seeds}")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table[GROUP_COLS + ["f1", "average_precision", "false_positive_rate"]].to_string(index=False))
    print(f"\nWritten to {out}/")


if __name__ == "__main__":
    main()
