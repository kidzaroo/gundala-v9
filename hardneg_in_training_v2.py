"""Hard negatives in training, per window size and model seed, on top of tunnel_vs_hardneg_v2.

One classifier and one training condition per run, one shared SLD split (``tvh.split_by_sld``, seed 42):

* ``included``: fit and threshold on tunnel (1) vs benign + hard negative (0).
* ``excluded``: fit and threshold on tunnel (1) vs ordinary benign (0); hard negatives never seen.

Both are scored on the same TEST set: tunnel + benign + hard negative. ``--seeds`` changes only the
model seed (weight init, shuffling); the split stays at seed 42, so every seed scores the same TEST rows.
Window sizes: 0 (per-query), 5, 10, 15, 30, 60 s.

    python hardneg_in_training_v2.py prepare   # captures -> features_multiwindow.parquet (v2 tunnel domains)
    python hardneg_in_training_v2.py run --features outputs/experiment_15_hardneg_in_training/features_multiwindow.parquet

``run`` writes to ``--output``:

* predictions.csv        every TEST event: seed, window, ids, true label, decision, tunnel probability
* metrics.csv            one row per seed and window
* inference_latency.csv  model time of single events (pipeline transform + predict_proba, one event per
                         call, features precomputed) on a fixed sample of TEST events
* results.csv            threshold and fit time per seed and window

Functions of tunnel_vs_hardneg_v2.py are imported unchanged.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import tunnel_vs_hardneg_v2 as tvh
from src.domain_utils import get_registrable_domain, normalize_query
from src.feature_extraction import add_event_features
from src.split import deduplicate
from src.window_features import WINDOW_FEATURE_COLUMNS, WINDOW_INPUT_COLUMNS, compute_window_features

logger = logging.getLogger("hardneg_in_training_v2")

WINDOWS = (0, 5, 10, 15, 30, 60)
CONDITIONS = {"excluded": ["tunnel", "benign"], "included": ["tunnel", "benign", "hard_negative"]}
FEATURE_SET = "query_only"
SPLIT_SEED = tvh.SEED  # the SLD split never changes; tvh.SEED is set to the model seed only around the fit
SEEDS = (42, 43, 44, 45, 46)
LATENCY_EVENTS = 10_000
# config.yaml defaults of the two models tvh.MODEL_PARAMS does not hold; no tuning
tvh.MODEL_PARAMS.setdefault("xgboost", {"n_estimators": 300, "learning_rate": 0.1, "max_depth": 6, "subsample": 0.8,
                                        "colsample_bytree": 0.8})
tvh.MODEL_PARAMS.setdefault("mlp", {"hidden_layer_sizes": [128, 64], "activation": "relu", "alpha": 0.0001,
                                    "batch_size": 256, "learning_rate_init": 0.001, "max_iter": 200,
                                    "early_stopping": False, "n_iter_no_change": 10})


def suffix(window: int) -> str:
    return f"__w{window:02d}"


# ----------------------------------------------------------------------------- prepare
def featurize(events: pd.DataFrame) -> pd.DataFrame:
    """tvh.featurize, but with the window features of every window size (suffixed columns)."""
    events, report = deduplicate(events)
    logger.info("dedupe: %s", report)
    events = add_event_features(events, tvh.AVAILABILITY)
    parts = [events]
    for window in WINDOWS[1:]:
        start = time.perf_counter()
        parts.append(compute_window_features(events[WINDOW_INPUT_COLUMNS], window).add_suffix(suffix(window)))
        logger.info("window %d s: %.0f s", window, time.perf_counter() - start)
    return pd.concat(parts, axis=1)


def prepare(args) -> None:
    """Same rows and labels as tvh.prepare (v2 tunnel domains); only the window columns differ."""
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    base = tvh.resolve_feature_selection("baseline").all_columns
    window_cols = [c + suffix(w) for w in WINDOWS[1:] for c in WINDOW_FEATURE_COLUMNS]
    columns = tvh.META + base + window_cols

    hard = tvh.read_events(args.hard_negative, "hard_negative")
    hard_keys = set(zip(hard["uid"], hard["timestamp"]))
    hard_slds = set(hard["query"].map(get_registrable_domain))
    del hard
    benign_slds = set()

    def keep_benign(record: dict) -> bool:
        sld = get_registrable_domain(normalize_query(record.get("query")))
        benign_slds.add(sld)
        group = f"{record.get('id.orig_h')}|{sld}".encode()
        return sld in hard_slds or zlib.crc32(group) % 100 < tvh.BENIGN_GROUP_PERCENT

    benign = featurize(tvh.read_events(args.benign, "benign", keep_benign))
    is_hard = pd.Series(list(zip(benign["uid"], benign["timestamp"])), index=benign.index).isin(hard_keys)
    group = (benign["src_ip"] + "|" + benign["sld"]).map(lambda g: zlib.crc32(g.encode()) % 100)
    benign["kind"] = np.where(is_hard, "hard_negative",
                              np.where(group < tvh.BENIGN_GROUP_PERCENT, "benign", "context"))
    counts = {"benign_rows_kept": int(len(benign)), **benign["kind"].value_counts().to_dict()}
    benign = benign.loc[benign["kind"] != "context", columns]

    tunnel = tvh.read_events(args.tunnel, "tunnel")
    domains = tvh.tunnel_domains(tunnel["query"], benign_slds, args.tunnel_slds)
    is_tunnel = tunnel["query"].map(get_registrable_domain).isin(domains)
    counts.update(tunnel_rows=int(len(tunnel)), tunnel_rows_dropped=int((~is_tunnel).sum()), tunnel_slds=domains)
    tunnel = featurize(tunnel[is_tunnel].reset_index(drop=True)).assign(kind="tunnel", label=1)
    counts["tunnel"] = int(len(tunnel))

    pd.concat([benign, tunnel[columns]], ignore_index=True).to_parquet(out / "features_multiwindow.parquet",
                                                                        index=False)
    (out / "prepare_counts.json").write_text(json.dumps(counts, indent=2))
    logger.info("prepare: %s", counts)


# ----------------------------------------------------------------------------- run
def load_window(path: Path, window: int) -> pd.DataFrame:
    """The table with the window columns of one window size under their plain names."""
    selection = tvh.select_features(window, FEATURE_SET)
    plain = [c for c in selection.all_columns if c not in WINDOW_FEATURE_COLUMNS]
    win = [c for c in selection.all_columns if c in WINDOW_FEATURE_COLUMNS]
    table = pd.read_parquet(path, columns=tvh.META + plain + [c + suffix(window) for c in win])
    return table.rename(columns={c + suffix(window): c for c in win})


def metrics_row(y: np.ndarray, flags: np.ndarray, proba: np.ndarray, kind: np.ndarray) -> dict:
    negative, hard, normal = y == 0, kind == "hard_negative", kind == "benign"
    tp, fp = int((flags & (y == 1)).sum()), int((flags & negative).sum())
    fn, tn = int((~flags & (y == 1)).sum()), int((~flags & negative).sum())
    recall = tp / (tp + fn) if tp + fn else float("nan")
    precision = tp / (tp + fp) if tp + fp else 0.0
    return {"n_test": int(len(y)), "n_hard_benign": int(hard.sum()), "n_normal_benign": int(normal.sum()),
            "n_tunnel": int((y == 1).sum()), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "fp_hard_benign": int((flags & hard).sum()), "fp_normal_benign": int((flags & normal).sum()),
            "fpr_hard_benign": float(flags[hard].mean()), "fpr_overall": fp / (fp + tn) if fp + tn else float("nan"),
            "recall": recall, "precision": precision,
            "f1_score": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "accuracy": (tp + tn) / len(y), "average_precision": float(average_precision_score(y, proba))}


def single_event_latency(pipeline, X: pd.DataFrame) -> np.ndarray:
    """Milliseconds of tvh.score for one event at a time, one thread (as tvh.stream_timing, model part only)."""
    clf = pipeline.named_steps["clf"]
    jobs = clf.get_params().get("n_jobs")
    if jobs is not None:
        clf.set_params(n_jobs=1)
    rows = [X.iloc[[i]] for i in range(len(X))]
    tvh.score(pipeline, rows[0])  # warm-up, not timed
    ms = np.empty(len(rows))
    for i, row in enumerate(rows):
        start = time.perf_counter()
        tvh.score(pipeline, row)
        ms[i] = (time.perf_counter() - start) * 1000
    if jobs is not None:
        clf.set_params(n_jobs=jobs)
    return ms


def append_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, mode="a", index=False, header=not path.exists())


def run(args) -> None:
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    path = Path(args.features) if args.features else out / "features_multiwindow.parquet"
    files = {name: out / f"{name}.csv" for name in ("predictions", "metrics", "inference_latency", "results")}
    for file in files.values():
        file.unlink(missing_ok=True)
    kinds = CONDITIONS[args.condition]
    for window in args.windows:
        table = load_window(path, window)
        tvh.SEED = SPLIT_SEED
        subset = tvh.split_by_sld(table)
        if window == args.windows[0]:
            pd.crosstab(table["kind"], subset).to_csv(out / "split_counts.csv")
        selection = tvh.select_features(window, FEATURE_SET)
        columns = selection.all_columns
        test = table[subset == "test"].reset_index(drop=True)
        y, kind = test["label"].to_numpy(), test["kind"].to_numpy()
        keep = table["kind"].isin(kinds).to_numpy()
        data, part = table[keep].reset_index(drop=True), subset[keep].reset_index(drop=True)
        del table
        # the same TEST events for every window and seed (the split and the row order do not change)
        timed = np.random.default_rng(SPLIT_SEED).permutation(len(test))[:args.latency_events or len(test)]
        timed.sort()
        for seed in args.seeds:
            tvh.SEED = seed
            pipeline, threshold, fit_seconds = tvh.fit_and_threshold(args.model, selection, data, part, args.n_jobs)
            tvh.SEED = SPLIT_SEED
            proba = tvh.score(pipeline, test[columns])
            flags = proba >= threshold
            append_csv(pd.DataFrame({
                "seed": seed, "window_seconds": window, "event_id": test["event_id"], "timestamp": test["timestamp"],
                "client_id": test["src_ip"], "sld": test["sld"], "traffic_category": kind, "y_true": y,
                "y_pred": flags.astype(int), "proba_tunnel": proba}), files["predictions"])
            row = {"seed": seed, "window_seconds": window, **metrics_row(y, flags, proba, kind)}
            append_csv(pd.DataFrame([row]), files["metrics"])
            latency = single_event_latency(pipeline, test.loc[timed, columns])
            append_csv(pd.DataFrame({"seed": seed, "window_seconds": window,
                                     "event_id": test.loc[timed, "event_id"].to_numpy(),
                                     "inference_latency_ms": latency}), files["inference_latency"])
            append_csv(pd.DataFrame([{"seed": seed, "window_seconds": window, "model": args.model,
                                      "condition": args.condition, "threshold": threshold,
                                      "n_features": len(columns), "fit_seconds": fit_seconds,
                                      "latency_median_ms": float(np.median(latency)),
                                      "latency_p95_ms": float(np.quantile(latency, 0.95))}]), files["results"])
            logger.info("w%02d seed %d: recall=%.4f precision=%.4f f1=%.4f fpr=%.5f fpr_hard=%.5f latency=%.3f ms",
                        window, seed, row["recall"], row["precision"], row["f1_score"], row["fpr_overall"],
                        row["fpr_hard_benign"], float(np.median(latency)))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["prepare", "run"])
    parser.add_argument("--benign", default="data/benign.json")
    parser.add_argument("--tunnel", default="data/tunnel.json")
    parser.add_argument("--hard-negative", default="data/hard_negative.json")
    parser.add_argument("--tunnel-slds", nargs="+", help="tunnel domains, when the automatic choice does not fit")
    parser.add_argument("--output", default="outputs/experiment_18_hardneg_in_training_v2")
    parser.add_argument("--features", help="features_multiwindow.parquet to read (default: in --output)")
    parser.add_argument("--windows", type=int, nargs="+", default=list(WINDOWS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS), help="model seeds (not the split)")
    parser.add_argument("--model", default="mlp", choices=["lightgbm", "random_forest", "xgboost", "mlp"])
    parser.add_argument("--condition", default="included", choices=list(CONDITIONS))
    parser.add_argument("--latency-events", type=int, default=LATENCY_EVENTS,
                        help="TEST events timed one by one per window and seed; 0 = all")
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    {"prepare": prepare, "run": run}[args.stage](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
