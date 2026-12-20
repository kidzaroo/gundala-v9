"""Does it help to put hard negatives in training? Per window size and classifier.

Two training conditions, one shared SLD split (that of ``tunnel_vs_hardneg.split_by_sld``):

* ``excluded``: fit and threshold on tunnel (1) vs ordinary benign (0); hard negatives never seen.
* ``included``: fit and threshold on tunnel (1) vs benign + hard negative (0).

Both are scored on the same TEST set: tunnel + benign + hard negative. Recall, precision, F1 and FPR
are given on that whole set, and FPR and precision/F1 also per negative kind, so the effect on
hard negatives is visible. Window sizes: 0 (per-query), 5, 10, 15, 30, 60 s.

    python hardneg_in_training.py prepare   # read the captures once, all window sizes -> features_multiwindow.parquet
    python hardneg_in_training.py run       # 6 windows x 2 models x 2 conditions -> results.csv, results.md

``--seeds`` repeats every fit with each model seed (the SLD split always uses seed 42, so every seed scores
the same TEST rows). Every TEST prediction is written to predictions.csv.

    python hardneg_in_training.py run --models mlp --conditions included --tag _mlp_seeds

Functions of tunnel_vs_hardneg.py are imported unchanged.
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
from sklearn.metrics import average_precision_score, roc_auc_score

import tunnel_vs_hardneg as tvh
from benchmark_saved import TOOL_SLD
from src.domain_utils import get_registrable_domain, normalize_query
from src.feature_extraction import add_event_features
from src.split import deduplicate
from src.window_features import WINDOW_FEATURE_COLUMNS, WINDOW_INPUT_COLUMNS, compute_window_features

logger = logging.getLogger("hardneg_in_training")

WINDOWS = (0, 5, 10, 15, 30, 60)
CONDITIONS = {"excluded": ["tunnel", "benign"], "included": ["tunnel", "benign", "hard_negative"]}
FEATURE_SET = "query_only"
SPLIT_SEED = tvh.SEED  # the SLD split never changes; tvh.SEED is set per model seed only around the fit
SEEDS = (42, 43, 44, 45, 46)
# config.yaml defaults of the two models tvh.MODEL_PARAMS does not hold; no tuning
tvh.MODEL_PARAMS.setdefault("xgboost", {"n_estimators": 300, "learning_rate": 0.1, "max_depth": 6, "subsample": 0.8,
                                        "colsample_bytree": 0.8})
tvh.MODEL_PARAMS.setdefault("mlp", {"hidden_layer_sizes": [128, 64], "activation": "relu", "alpha": 0.0001,
                                    "batch_size": 256, "learning_rate_init": 0.001, "max_iter": 200,
                                    "early_stopping": False, "n_iter_no_change": 10})


def suffix(window: int) -> str:
    return f"__w{window:02d}"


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
    """Same rows and labels as tvh.prepare; only the window columns differ."""
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    base = tvh.resolve_feature_selection("baseline").all_columns
    window_cols = [c + suffix(w) for w in WINDOWS[1:] for c in WINDOW_FEATURE_COLUMNS]
    columns = tvh.META + base + window_cols

    hard = tvh.read_events(args.hard_negative, "hard_negative")
    hard_keys = set(zip(hard["uid"], hard["timestamp"]))
    hard_slds = set(hard["query"].map(get_registrable_domain))
    del hard

    def keep_benign(record: dict) -> bool:
        sld = get_registrable_domain(normalize_query(record.get("query")))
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
    is_tool = tunnel["query"].map(get_registrable_domain).str.fullmatch(TOOL_SLD)
    tunnel = featurize(tunnel[is_tool].reset_index(drop=True)).assign(kind="tunnel", label=1)
    counts["tunnel"] = int(len(tunnel))

    pd.concat([benign, tunnel[columns]], ignore_index=True).to_parquet(out / "features_multiwindow.parquet",
                                                                        index=False)
    (out / "prepare_counts.json").write_text(json.dumps(counts, indent=2))
    logger.info("prepare: %s", counts)


def load_window(path: Path, window: int) -> pd.DataFrame:
    """The table with the window columns of one window size under their plain names."""
    selection = tvh.select_features(window, FEATURE_SET)
    plain = [c for c in selection.all_columns if c not in WINDOW_FEATURE_COLUMNS]
    win = [c for c in selection.all_columns if c in WINDOW_FEATURE_COLUMNS]
    table = pd.read_parquet(path, columns=tvh.META + plain + [c + suffix(window) for c in win])
    return table.rename(columns={c + suffix(window): c for c in win})


def metrics(y: np.ndarray, flags: np.ndarray) -> dict:
    tp, fp = int((flags & (y == 1)).sum()), int((flags & (y == 0)).sum())
    fn, tn = int((~flags & (y == 1)).sum()), int((~flags & (y == 0)).sum())
    recall = tp / (tp + fn) if tp + fn else float("nan")
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"recall": recall, "precision": precision, "f1": f1, "fpr": fp / (fp + tn) if fp + tn else float("nan"),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def run(args) -> None:
    out = Path(args.output)
    path = out / "features_multiwindow.parquet"
    predictions = out / f"predictions{args.tag}.csv"
    predictions.unlink(missing_ok=True)
    rows = []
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
        for model in args.models:
            for condition in args.conditions:
                keep = table["kind"].isin(CONDITIONS[condition]).to_numpy()
                data, part = table[keep].reset_index(drop=True), subset[keep].reset_index(drop=True)
                for seed in args.seeds:
                    tvh.SEED = seed
                    pipeline, threshold, fit_seconds = tvh.fit_and_threshold(model, selection, data, part,
                                                                             args.n_jobs)
                    tvh.SEED = SPLIT_SEED
                    proba = tvh.score(pipeline, test[columns])
                    flags = proba >= threshold
                    pd.DataFrame({"seed": seed, "window_seconds": window, "event_id": test["event_id"],
                                  "timestamp": test["timestamp"], "client_id": test["src_ip"], "sld": test["sld"],
                                  "traffic_category": kind, "y_true": y, "y_pred": flags.astype(int),
                                  "proba_tunnel": proba}).to_csv(predictions, mode="a", index=False,
                                                                 header=not predictions.exists())
                    row = {"seed": seed, "window_seconds": window, "model": model,
                           "hard_negative_in_training": condition == "included",
                           "threshold": threshold, "n_features": len(columns), "fit_seconds": fit_seconds,
                           **metrics(y, flags),
                           "roc_auc": float(roc_auc_score(y, proba)),
                           "pr_auc": float(average_precision_score(y, proba)),
                           "fpr_benign": float(flags[kind == "benign"].mean()),
                           "fpr_hard_negative": float(flags[kind == "hard_negative"].mean())}
                    for negative in ("benign", "hard_negative"):  # tunnel vs one kind of negative only
                        sub = (kind == "tunnel") | (kind == negative)
                        m = metrics(y[sub], flags[sub])
                        row.update({f"precision_vs_{negative}": m["precision"], f"f1_vs_{negative}": m["f1"]})
                    rows.append(row)
                    logger.info("w%02d %s %s seed %d: recall=%.4f precision=%.4f f1=%.4f fpr=%.5f fpr_hn=%.5f",
                                window, model, condition, seed, row["recall"], row["precision"], row["f1"],
                                row["fpr"], row["fpr_hard_negative"])
                    pd.DataFrame(rows).to_csv(out / f"results{args.tag}.csv", index=False)
        del table
    write_markdown(pd.DataFrame(rows), out / f"results{args.tag}.md")


def write_markdown(results: pd.DataFrame, path: Path) -> None:
    pct = lambda v: f"{100 * v:.3f}"  # noqa: E731
    lines = ["# Hard negative in training: excluded vs included", "",
             "TEST = tunnel + benign + hard negative (same SLD split for every row). Values in %.", ""]
    for model, part in results.groupby("model", sort=False):
        lines += [f"## {model}", "",
                  "| window | HN in train | seed | recall | precision | F1 | FPR (all neg) | FPR benign | FPR hard neg "
                  "| precision vs HN | F1 vs HN | threshold |",
                  "|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        part = part.assign(seed=part["seed"] if "seed" in part else SPLIT_SEED)  # older results have no seed
        for _, r in part.sort_values(["window_seconds", "hard_negative_in_training", "seed"]).iterrows():
            lines.append(f"| {'per-query' if r.window_seconds == 0 else f'{r.window_seconds} s'} "
                         f"| {'yes' if r.hard_negative_in_training else 'no'} | {r.seed} | {pct(r.recall)} | {pct(r.precision)} "
                         f"| {pct(r.f1)} | {pct(r.fpr)} | {pct(r.fpr_benign)} | {pct(r.fpr_hard_negative)} "
                         f"| {pct(r.precision_vs_hard_negative)} | {pct(r.f1_vs_hard_negative)} | {r.threshold:.4f} |")
        lines.append("")
    path.write_text("\n".join(lines))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["prepare", "run", "markdown"])
    parser.add_argument("--benign", default="data/benign.json")
    parser.add_argument("--tunnel", default="data/tunnel.json")
    parser.add_argument("--hard-negative", default="data/hard_negative.json")
    parser.add_argument("--windows", type=int, nargs="+", default=list(WINDOWS))
    parser.add_argument("--output", default="outputs/experiment_15_hardneg_in_training")
    parser.add_argument("--models", nargs="+", default=list(tvh.MODELS),
                        choices=["lightgbm", "random_forest", "xgboost", "mlp"])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS), help="model seeds (not the split)")
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    parser.add_argument("--tag", default="", help="suffix of the result files, e.g. _xgboost")
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.stage == "markdown":
        out = Path(args.output)
        write_markdown(pd.read_csv(out / f"results{args.tag}.csv"), out / f"results{args.tag}.md")
    else:
        {"prepare": prepare, "run": run}[args.stage](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
