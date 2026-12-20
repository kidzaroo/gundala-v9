"""Rate ablation of the tunnel vs hard-negative task: does the 15 s window model need fast tunnels?

The tunnel events of ``tunnel.json`` are thinned to one in 10, 100 and 1000 (nested random
subsets, window features recomputed on what is left). Models are trained on one rate or on a
mix of rates and scored on

* the tunnel TEST SLDs of ``tunnel_vs_hardneg.py run`` at every rate,
* ``tunnel-gt.json`` (one domain, never used for fitting or thresholds), as recorded and thinned to one in 10,
* the hard-negative TEST SLDs, for the false positive rate.

Needs ``features.parquet``, ``split_manifest.csv``, ``results.csv`` and ``models/`` of that run::

    python tunnel_rate_ablation.py

Existing files are imported, never modified.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import tunnel_vs_hardneg as base
from src.domain_utils import get_registrable_domain
from src.window_features import WINDOW_FEATURE_COLUMNS, WINDOW_INPUT_COLUMNS, compute_window_features

logger = logging.getLogger("tunnel_rate_ablation")

RATES = (1, 10, 100, 1000)  # keep one event in N
TRAINING = {"rate 1 (saved model)": (1,), "rate 1/10": (10,), "rate 1/100": (100,), "mixed 1 + 1/10 + 1/100": (1, 10, 100)}
EXTERNAL_RATES = (1, 10)


def thin(tunnel: pd.DataFrame, keep_one_in: int) -> pd.DataFrame:
    """Events whose uniform draw falls below ``1 / keep_one_in``, with their window recomputed."""
    if keep_one_in == 1:
        return tunnel
    part = tunnel[tunnel["draw"] < 1.0 / keep_one_in].reset_index(drop=True)
    part[WINDOW_FEATURE_COLUMNS] = compute_window_features(part[WINDOW_INPUT_COLUMNS], base.WINDOW).to_numpy()
    return part


def with_draw(tunnel: pd.DataFrame, seed: int) -> pd.DataFrame:
    return tunnel.assign(draw=np.random.default_rng(seed).random(len(tunnel)))


def recall_row(pipeline, threshold: float, columns: list[str], events: pd.DataFrame) -> dict:
    flags = base.score(pipeline, events[columns]) >= threshold
    sessions = base.session_summary(events, flags)
    return {"events": len(events), "recall": float(flags.mean()), "sessions": sessions["sessions"],
            "sessions_detected": sessions["sessions_detected"], "detect_median_s": sessions["detect_median_s"],
            "detect_max_s": sessions["detect_max_s"]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="outputs/experiment_11_tunnel_vs_hardneg", help="directory of the base run")
    parser.add_argument("--external-tunnel", default="data/tunnel-gt.json")
    parser.add_argument("--tunnel-slds", nargs="+", default=["ggy666.tk"])
    parser.add_argument("--output", default="outputs/experiment_12_rate_ablation")
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run, out = Path(args.run), Path(args.output)
    (out / "models").mkdir(parents=True, exist_ok=True)

    table = pd.read_parquet(run / "features.parquet")
    table = table[table["kind"].isin(["tunnel", "hard_negative"])].reset_index(drop=True)
    manifest = pd.read_csv(run / "split_manifest.csv").set_index("event_id")["subset"]
    table["subset"] = manifest.reindex(table["event_id"]).to_numpy()
    hard = table[table["kind"] == "hard_negative"]
    hard_test = hard[hard["subset"] == "test"]

    tunnel = table[table["kind"] == "tunnel"].reset_index(drop=True)
    # features.parquet keeps no subdomain or dst_ip; the query-only window features need the first only
    tunnel["subdomain"] = [query[: -len(sld) - 1] for query, sld in zip(tunnel["query"], tunnel["sld"])]
    tunnel["dst_ip"] = None
    tunnel = with_draw(tunnel, base.SEED)
    thinned = {rate: thin(tunnel, rate) for rate in RATES}

    external = base.read_events(args.external_tunnel, "external")
    external = external[external["query"].map(get_registrable_domain).isin(args.tunnel_slds)].reset_index(drop=True)
    external = with_draw(base.featurize(external), base.SEED + 1)
    scored = {f"tunnel.json test, rate 1/{rate}": frame[frame["subset"] == "test"].reset_index(drop=True)
              for rate, frame in thinned.items()}
    scored.update({f"{Path(args.external_tunnel).name}, rate 1/{rate}": thin(external, rate) for rate in EXTERNAL_RATES})

    saved = pd.read_csv(run / "results.csv").set_index("config")
    rows = []

    def evaluate(training: str, window: int, model: str, pipeline, threshold: float) -> None:
        columns = base.select_features(window, "query_only").all_columns
        fpr = float((base.score(pipeline, hard_test[columns]) >= threshold).mean())
        for name, events in scored.items():
            rows.append({"training": training, "window_seconds": window, "model": model, "threshold": threshold,
                         "fpr_hard_negative_test": fpr, "scored_on": name,
                         **recall_row(pipeline, threshold, columns, events)})
        logger.info("%s / w%02d / %s: fpr=%.5f", training, window, model, fpr)
        pd.DataFrame(rows).to_csv(out / "rate_ablation.csv", index=False)

    selection = base.select_features(base.WINDOW, "query_only")
    for model in base.MODELS:
        config = f"hardneg_w00_{model}_query_only"  # per-query reference: thinning does not change its features
        evaluate("rate 1 (saved model)", 0, model, joblib.load(run / "models" / f"{config}.joblib"),
                 float(saved.loc[config, "threshold"]))
        for training, rates in TRAINING.items():
            if rates == (1,):
                config = f"hardneg_w{base.WINDOW:02d}_{model}_query_only"
                pipeline, threshold = joblib.load(run / "models" / f"{config}.joblib"), float(saved.loc[config, "threshold"])
            else:
                data = pd.concat([hard] + [thinned[rate] for rate in rates], ignore_index=True)
                pipeline, threshold, _ = base.fit_and_threshold(model, selection, data, data["subset"], args.n_jobs)
                joblib.dump(pipeline, out / "models" / f"w{base.WINDOW:02d}_{model}_{'_'.join(map(str, rates))}.joblib")
            evaluate(training, base.WINDOW, model, pipeline, threshold)
    return 0


if __name__ == "__main__":
    sys.exit(main())
