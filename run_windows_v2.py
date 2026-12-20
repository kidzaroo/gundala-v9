"""Run every stage of tunnel_vs_hardneg_v2.py once per window size.

tunnel_vs_hardneg_v2.py computes one window size (its ``WINDOW`` constant, 15 s). This runner sets
that constant and calls the unchanged stages, one output directory per window::

    python run_windows_v2.py                      # 5, 10, 30 and 60 s
    python run_windows_v2.py --windows 5 60

Per-query configurations do not depend on the window; they are refitted in each run and come out
the same. ``window_comparison.csv`` puts the window configurations of all runs side by side,
together with the 15 s run in outputs/experiment_13_tunnel_vs_hardneg_v2 when it exists.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

import tunnel_vs_hardneg_v2 as v2

STAGES = ("prepare", "run", "report", "external", "unseen")
TABLES = ("results.csv", "unseen_domains.csv", "external_{name}.csv")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--windows", type=int, nargs="+", default=[5, 10, 30, 60])
    parser.add_argument("--output", default="outputs/experiment_14_windows_v2")
    parser.add_argument("--external-tunnel", default="data/tunnel-gt.json")
    parser.add_argument("--reference", default="outputs/experiment_13_tunnel_vs_hardneg_v2",
                        help="finished 15 s run to include in the comparison")
    args = parser.parse_args(argv)
    out = Path(args.output)

    runs = {}
    for window in args.windows:
        v2.WINDOW = window
        runs[window] = out / f"w{window:02d}"
        for stage in STAGES:
            v2.main([stage, "--output", str(runs[window]), "--external-tunnel", args.external_tunnel])
    if (Path(args.reference) / "results.csv").is_file():
        runs[15] = Path(args.reference)

    for table in TABLES:
        file = table.format(name=Path(args.external_tunnel).stem)
        parts = [pd.read_csv(run / file).assign(run_window=window) for window, run in sorted(runs.items())
                 if (run / file).is_file()]
        pd.concat(parts, ignore_index=True).to_csv(out / f"window_comparison_{file}", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
