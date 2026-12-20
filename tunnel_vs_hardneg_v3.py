"""GraphTunnel vs the v2 classifiers on the same data, split, threshold rule and metrics.

GraphTunnel (Gao et al., IEEE TIFS 2024, doi 10.1109/TIFS.2024.3443596) as ported in
``graphtunnel-repro/``: per gateway, the last K resolution paths form a star graph (a zero gateway
node plus one node per query). Node features F1-F7 and edge feature F8 are summarised by mean, std,
max and median; the repro classifies those graph statistics instead of running a GNN, and so does
this script.

Adapted to ``tunnel_vs_hardneg_v2.py``:

* Gateway = ``(src_ip, SLD)``, the group of the v2 window. Every event gets the graph of the last
  ``K_PATHS`` events of its gateway, itself included, in ``(timestamp, event_id)`` order: causal and one
  score per event, so GraphTunnel is scored on exactly the TEST rows of v2 (the repro used
  non-overlapping windows labelled by majority vote).
* F1 record-type score, F2 subdomain length, F3 longest label, F4 consonant runs > 4 in the longest
  label, F5 its entropy, F6 first TTL, F7 IP length (``ip_len`` / ``ip_length``), F8 rtt (edge).
  The subdomain is the project's ``subdomain`` column (public-suffix aware), not the last two labels.
* ``graphtunnel_query_only``: F1-F5 (20 columns), main comparison. ``graphtunnel_all``: F1-F8
  (32 columns, as in the paper), ablation: F6-F8 depend on the capture environment.

Stages::

    python tunnel_vs_hardneg_v3.py prepare  # captures -> features.parquet (v2 columns + graph columns)
    python tunnel_vs_hardneg_v3.py run      # v2 per-query, v2 15 s window and GraphTunnel x 4 models
    python tunnel_vs_hardneg_v3.py run --feature-sets graphtunnel_query_only graphtunnel_all --device cuda
                                            # GraphTunnel only (--models to pick classifiers)
    python tunnel_vs_hardneg_v3.py unseen   # recall on held-out tunnel domains (main task)
    python tunnel_vs_hardneg_v3.py report   # figures/comparison.png

Functions of tunnel_vs_hardneg_v2.py are reused; five of them are replaced inside that module
(``read_events``, ``select_features``, ``make_pipeline``, ``stream_timing``, ``importance_table``) so that
``tvh.evaluate``, ``tvh.stream_sample`` and ``tvh.fit_and_threshold`` handle the graph features unchanged.
Not ported from the repro: wildcard noise, G2M + CNN tool identification, PCAP/CSV loading.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
import time
import zlib
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import tunnel_vs_hardneg_v2 as tvh
from src.data_loader import EVENT_COLUMNS, iter_json_records, make_event_id, normalize_record
from src.domain_utils import get_registrable_domain, normalize_query, parse_domain
from src.feature_extraction import add_event_features
from src.feature_policy import FeatureSelection, resolve_feature_selection
from src.models import build_pipeline
from src.validation import UNKNOWN_SRC

logger = logging.getLogger("tunnel_vs_hardneg_v3")

K_PATHS = 20  # paths per graph (graphtunnel-repro/config.yaml)
MODELS = ("lightgbm", "random_forest", "xgboost", "mlp")
# config.yaml defaults of the two models tvh.MODEL_PARAMS does not hold; no tuning
tvh.MODEL_PARAMS.setdefault("xgboost", {"n_estimators": 300, "learning_rate": 0.1, "max_depth": 6, "subsample": 0.8,
                                        "colsample_bytree": 0.8})
tvh.MODEL_PARAMS.setdefault("mlp", {"hidden_layer_sizes": [128, 64], "activation": "relu", "alpha": 0.0001,
                                    "batch_size": 256, "learning_rate_init": 0.001, "max_iter": 200,
                                    "early_stopping": False, "n_iter_no_change": 10})

# ----------------------------------------------------------------------------- GraphTunnel features
# F1: record type user-coverage score (Table II of the paper; others 0), from graphtunnel-repro
RECORD_TYPE_SCORE = {
    "A": 0.99948, "AAAA": 0.82082, "CNAME": 0.08193, "PTR": 0.06972, "MX": 0.06777, "NS": 0.06137,
    "SRV": 0.03909, "TXT": 0.02235, "SOA": 0.01307, "ANY": 0.01113, "CAA": 0.00812, "DS": 0.00409,
    "NSEC": 0.00407, "DNSKEY": 0.00318, "HTTPS": 0.00275, "NSEC3": 0.00236, "RRSIG": 0.00181, "SPF": 0.00144,
}
VOWELS = set("aeiou")
ALLOWED = set("abcdefghijklmnopqrstuvwxyz0123456789-_.")
NODE_FEATURES = ["f1_qtype_score", "f2_sub_len", "f3_max_label", "f4_consonant_runs", "f5_entropy", "f6_ttl",
                 "f7_size"]
QUERY_NODE_FEATURES = NODE_FEATURES[:5]
STATS = ("mean", "std", "max", "med")
GRAPH_COLUMNS = ([f"gt_node_{s}_{f}" for s in STATS for f in NODE_FEATURES]
                 + [f"gt_edge_{s}_f8_rtt" for s in STATS])  # repro order: node stats, then edge stats
GRAPH_FEATURE_SETS = {
    "graphtunnel_query_only": [f"gt_node_{s}_{f}" for s in STATS for f in QUERY_NODE_FEATURES],
    "graphtunnel_all": GRAPH_COLUMNS,
}


def consecutive_consonant_runs(label: str) -> int:
    """F4: runs of more than 4 consonants; hyphens split runs (graphtunnel-repro)."""
    count = 0
    for part in re.split(r"-+", label.lower()):
        run = 0
        for ch in part:
            if ch.isalpha() and ch not in VOWELS:
                run += 1
                count += run == 5
            else:
                run = 0
    return count


def shannon_entropy(text: str) -> float:
    """F5: entropy over the domain charset (graphtunnel-repro)."""
    text = "".join(ch for ch in text.lower() if ch in ALLOWED)
    if not text:
        return 0.0
    counts = pd.Series(list(text)).value_counts().to_numpy() / len(text)
    return float(-(counts * np.log2(counts)).sum())


def subdomain_features(subdomain: str) -> tuple:
    """F2-F5 of one subdomain."""
    if not subdomain:
        return 0.0, 0.0, 0.0, 0.0
    longest = max(subdomain.split("."), key=len)
    return float(len(subdomain)), float(len(longest)), float(consecutive_consonant_runs(longest)), \
        shannon_entropy(longest)


def node_features(events: pd.DataFrame) -> np.ndarray:
    """F1-F7 per event, plus F8 (rtt) as the last column. Missing TTL, size and rtt are 0, as in the repro."""
    subdomains = events["subdomain"].fillna("").astype(str)
    lexical = {s: subdomain_features(s) for s in subdomains.unique()}
    f1 = events["qtype_name"].map(lambda q: RECORD_TYPE_SCORE.get(str(q), 0.0)).to_numpy(float)
    f2_5 = np.array([lexical[s] for s in subdomains], dtype=float).reshape(-1, 4)
    f6 = events["ttls"].map(lambda v: float(v[0]) if isinstance(v, (list, tuple, np.ndarray)) and len(v) else 0.0)
    f7 = pd.to_numeric(events["size_bytes"], errors="coerce").fillna(0.0)
    f8 = pd.to_numeric(events["rtt"], errors="coerce").fillna(0.0).clip(lower=0.0)
    return np.column_stack([f1, f2_5, f6.to_numpy(float), f7.to_numpy(float), f8.to_numpy(float)])


class GraphWindow:
    """Last ``k`` nodes per gateway; ``update`` adds one node and returns the 32 graph statistics."""

    def __init__(self, k: int = K_PATHS):
        self.nodes = defaultdict(lambda: deque(maxlen=k))

    def update(self, gateway, node: np.ndarray) -> np.ndarray:
        window = self.nodes[gateway]
        window.append(node)
        paths = np.asarray(window)
        nodes = np.vstack([np.zeros(len(NODE_FEATURES)), paths[:, :-1]])  # zero gateway node + query nodes
        edges = paths[:, -1:]
        return np.concatenate([nodes.mean(0), nodes.std(0), nodes.max(0), np.median(nodes, 0),
                               edges.mean(0), edges.std(0), edges.max(0), np.median(edges, 0)])


def graph_features(events: pd.DataFrame) -> pd.DataFrame:
    """Graph statistics of every event (``events`` needs per-event features and ``sld``)."""
    order = np.lexsort((events["event_id"].to_numpy(), events["timestamp"].to_numpy()))
    nodes = node_features(events)
    gateways = list(zip(events["src_ip"], events["sld"]))
    window, out = GraphWindow(), np.empty((len(events), len(GRAPH_COLUMNS)))
    for i in order:
        out[i] = window.update(gateways[i], nodes[i])
    return pd.DataFrame(out, columns=GRAPH_COLUMNS, index=events.index)


# ----------------------------------------------------------------------------- replaced in tvh
def read_events(path: str, source: str, keep=None, chunk_rows: int = 400_000) -> pd.DataFrame:
    """``tvh.read_events`` plus ``size_bytes`` (Zeek ``ip_len`` in the tunnel capture, ``ip_length`` in benign)."""
    file = Path(path)
    frames, rows = [], []
    columns = EVENT_COLUMNS + ["uid", "rtt", "size_bytes"]
    for position, record, _ in iter_json_records(file, "jsonl"):
        if record is None or (keep is not None and not keep(record)):
            continue
        values, _ = normalize_record(record, tvh.FIELD_MAPPING, ("timestamp",))
        if values is None:
            continue
        values.update(event_id=make_event_id(source, position), label=0, source_file=file.name,
                      source_line=position, uid=record.get("uid"), rtt=record.get("rtt"),
                      size_bytes=record.get("ip_len", record.get("ip_length")))
        values["src_ip"] = values["src_ip"] or UNKNOWN_SRC
        rows.append(values)
        if len(rows) >= chunk_rows:
            frames.append(pd.DataFrame(rows, columns=columns))
            rows.clear()
    if rows:
        frames.append(pd.DataFrame(rows, columns=columns))
    events = pd.concat(frames, ignore_index=True)
    events[["rtt", "size_bytes"]] = events[["rtt", "size_bytes"]].astype("float64")
    return events


def select_features(window: int, feature_set: str):
    if feature_set in GRAPH_FEATURE_SETS:
        columns = list(GRAPH_FEATURE_SETS[feature_set])
        return FeatureSelection(continuous=columns, binary=[], categorical=[], event_columns=[],
                                window_columns=columns)
    return _v2_select_features(window, feature_set)


DEVICE = "cpu"


def make_pipeline(model: str, selection, y: np.ndarray, n_jobs: int):
    """``tvh.make_pipeline`` with ``--device`` (cuda: XGBoost and MLP on the GPU)."""
    counts = {0: int((y == 0).sum()), 1: int((y == 1).sum())}
    return build_pipeline(model, continuous=selection.continuous, binary=selection.binary,
                          categorical=selection.categorical, balancing=tvh.BALANCING,
                          model_params=tvh.MODEL_PARAMS[model], random_seed=tvh.SEED, n_jobs=n_jobs,
                          train_class_counts=counts, device=DEVICE)


def stream_timing(pipeline, columns: list[str], window: int, sample: pd.DataFrame) -> dict:
    """``tvh.stream_timing`` for v2 and graph configurations, and for models without ``n_jobs`` (MLP).

    One event at a time: per-query features, window or graph update, then the model (one thread).
    For graph configurations ``stream_window_median_ms`` holds the graph update.
    """
    graph_config = columns[0].startswith("gt_")
    clf = pipeline.named_steps["clf"]
    jobs = clf.get_params().get("n_jobs")
    if jobs is not None:
        clf.set_params(n_jobs=1)
    parse_domain.cache_clear()
    graph = GraphWindow() if graph_config else None
    extractor = tvh.StreamingWindowFeatureExtractor(window) if window and not graph_config else None
    parts = []
    for i in range(len(sample)):
        row = sample.iloc[[i]].reset_index(drop=True)
        t0 = time.perf_counter()
        features = add_event_features(row, tvh.AVAILABILITY)
        t1 = time.perf_counter()
        if graph is not None:
            stats = graph.update((features.at[0, "src_ip"], features.at[0, "sld"]), node_features(features)[0])
            features = pd.DataFrame([stats], columns=GRAPH_COLUMNS)
        elif extractor is not None:
            record = features.iloc[0]
            state = extractor.update(**{c: record[c] for c in tvh.WINDOW_INPUT_COLUMNS if c != "event_id"})
            features = pd.concat([features, pd.DataFrame([state])], axis=1)
        t2 = time.perf_counter()
        tvh.score(pipeline, features[columns])
        parts.append((t1 - t0, t2 - t1, time.perf_counter() - t2))
    if jobs is not None:
        clf.set_params(n_jobs=jobs)
    ms = np.array(parts) * 1000
    total = ms.sum(axis=1)
    return {"stream_events": len(parts), "stream_median_ms": float(np.median(total)),
            "stream_p95_ms": float(np.quantile(total, 0.95)), "stream_p99_ms": float(np.quantile(total, 0.99)),
            "stream_features_median_ms": float(np.median(ms[:, 0])),
            "stream_window_median_ms": float(np.median(ms[:, 1])),
            "stream_model_median_ms": float(np.median(ms[:, 2]))}


def importance_table(pipeline, selection, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    """``tvh.importance_table``; a model without native importance (MLP) gets permutation importance only."""
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "booster_") or hasattr(clf, "feature_importances_"):
        return _v2_importance_table(pipeline, selection, X, y)
    sample = X.sample(min(tvh.PERMUTATION_ROWS, len(X)), random_state=tvh.SEED)
    permuted = tvh.permutation_importance(pipeline, sample, y[X.index.get_indexer(sample.index)],
                                          scoring="roc_auc", n_repeats=3, random_state=tvh.SEED)
    return pd.DataFrame({"feature": X.columns, "importance": np.nan,
                         "permutation_auc_drop": permuted.importances_mean})


_v2_select_features, _v2_importance_table = tvh.select_features, tvh.importance_table
tvh.read_events, tvh.select_features, tvh.importance_table = read_events, select_features, importance_table
tvh.make_pipeline, tvh.stream_timing = make_pipeline, stream_timing


def method(feature_set: str) -> str:
    return "graphtunnel" if feature_set in GRAPH_FEATURE_SETS else "v2"


# ----------------------------------------------------------------------------- prepare
def featurize(events: pd.DataFrame) -> pd.DataFrame:
    """``tvh.featurize`` (per-query + 15 s window) plus the graph statistics."""
    events = tvh.featurize(events)
    return pd.concat([events, graph_features(events)], axis=1)


def prepare(args) -> None:
    """As ``tvh.prepare``; graphs are built before the ``context`` rows are dropped."""
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    columns = tvh.META + resolve_feature_selection("sliding_window").all_columns + GRAPH_COLUMNS

    hard = read_events(args.hard_negative, "hard_negative")
    hard_keys = set(zip(hard["uid"], hard["timestamp"]))
    hard_slds = set(hard["query"].map(get_registrable_domain))
    del hard

    benign_slds = set()

    def keep_benign(record: dict) -> bool:
        sld = get_registrable_domain(normalize_query(record.get("query")))
        benign_slds.add(sld)
        group = f"{record.get('id.orig_h')}|{sld}".encode()
        return sld in hard_slds or zlib.crc32(group) % 100 < tvh.BENIGN_GROUP_PERCENT

    benign = featurize(read_events(args.benign, "benign", keep_benign))
    is_hard = pd.Series(list(zip(benign["uid"], benign["timestamp"])), index=benign.index).isin(hard_keys)
    group = (benign["src_ip"] + "|" + benign["sld"]).map(lambda g: zlib.crc32(g.encode()) % 100)
    benign["kind"] = np.where(is_hard, "hard_negative",
                              np.where(group < tvh.BENIGN_GROUP_PERCENT, "benign", "context"))
    counts = {"benign_rows_kept": int(len(benign)), **benign["kind"].value_counts().to_dict()}
    benign = benign.loc[benign["kind"] != "context", columns]

    tunnel = read_events(args.tunnel, "tunnel")
    counts["tunnel_rows"] = int(len(tunnel))
    domains = tvh.tunnel_domains(tunnel["query"], benign_slds, args.tunnel_slds)
    slds = tunnel["query"].map(get_registrable_domain)
    is_tunnel = slds.isin(domains)
    counts["tunnel_rows_dropped"] = int((~is_tunnel).sum())
    counts["tunnel_slds_dropped"] = slds[~is_tunnel].value_counts().to_dict()
    counts["tunnel_slds"] = domains
    tunnel = featurize(tunnel[is_tunnel].reset_index(drop=True)).assign(kind="tunnel", label=1)
    counts["tunnel"] = int(len(tunnel))
    (out / "benign_slds.txt").write_text("\n".join(sorted(benign_slds)))

    pd.concat([benign, tunnel[columns]], ignore_index=True).to_parquet(out / "features.parquet", index=False)
    (out / "prepare_counts.json").write_text(json.dumps(counts, indent=2))
    logger.info("features.parquet: %s", counts)


# ----------------------------------------------------------------------------- run
FEATURE_SETS = {  # --feature-sets name -> (window seconds, feature set)
    "v2_w00": (0, "query_only"), "v2_w15": (tvh.WINDOW, "query_only"),
    "graphtunnel_query_only": (0, "graphtunnel_query_only"), "graphtunnel_all": (0, "graphtunnel_all"),
}


def run(args) -> None:
    out = Path(args.output)
    (out / "models").mkdir(exist_ok=True)
    table = pd.read_parquet(out / "features.parquet")
    subset = tvh.split_by_sld(table)
    table.assign(subset=subset)[["event_id", "kind", "sld", "subset"]].to_csv(out / "split_manifest.csv", index=False)
    pd.crosstab(table["kind"], subset).to_csv(out / "split_counts.csv")

    sample = tvh.stream_sample(args)
    main = [FEATURE_SETS[name] for name in args.feature_sets if name != "graphtunnel_all"]
    configs = [(task, window, model, fs) for task in tvh.TASKS for window, fs in main for model in args.models]
    if "graphtunnel_all" in args.feature_sets:  # ablation, main task only
        configs += [("hardneg", 0, model, "graphtunnel_all") for model in args.models]
    outputs = [tvh.evaluate(table, subset, *config, sample, args, out) for config in configs]

    results = pd.DataFrame([o["result"] for o in outputs])
    results.insert(1, "method", results["feature_set"].map(method))
    results.to_csv(out / "results.csv", index=False)
    for key, file in (("by_sld", "recall_by_sld.csv"), ("false_by_sld", "false_positives_by_sld.csv"),
                      ("importance", "feature_importance.csv")):
        pd.concat([o[key] for o in outputs], ignore_index=True).to_csv(out / file, index=False)


# ----------------------------------------------------------------------------- unseen tunnel domains
def unseen(args) -> None:
    """``tvh.unseen`` over the main feature sets of ``--feature-sets`` (``graphtunnel_all`` is skipped)."""
    out = Path(args.output)
    table = pd.read_parquet(out / "features.parquet")
    manifest = pd.read_csv(out / "split_manifest.csv").set_index("event_id")["subset"]
    table = table[table["kind"].isin(["tunnel", "hard_negative"])].reset_index(drop=True)
    subset = manifest.reindex(table["event_id"]).reset_index(drop=True)
    is_tunnel = (table["kind"] == "tunnel").to_numpy()
    hard_test = table[(table["kind"] == "hard_negative") & (subset == "test")]
    tunnel_rows = np.flatnonzero(is_tunnel)
    folds = GroupKFold(n_splits=tvh.UNSEEN_FOLDS).split(tunnel_rows, groups=table.loc[is_tunnel, "sld"])
    held_out = [tunnel_rows[test] for _, test in folds]
    rows = []
    for window, feature_set in (FEATURE_SETS[name] for name in args.feature_sets if name != "graphtunnel_all"):
        selection = select_features(window, feature_set)
        columns = selection.all_columns
        for model in args.models:
            for fold, rows_held in enumerate(held_out):
                held = np.zeros(len(table), dtype=bool)
                held[rows_held] = True
                pipeline, threshold, _ = tvh.fit_and_threshold(model, selection, table[~held].reset_index(drop=True),
                                                               subset[~held].reset_index(drop=True), args.n_jobs)
                fpr = float((tvh.score(pipeline, hard_test[columns]) >= threshold).mean())
                flags = pd.Series(tvh.score(pipeline, table.loc[held, columns]) >= threshold)
                per_sld = flags.groupby(table.loc[held, "sld"].to_numpy()).agg(events="size", recall="mean")
                for sld, row in per_sld.iterrows():
                    rows.append({"method": method(feature_set), "window_seconds": window, "feature_set": feature_set,
                                 "model": model, "fold": fold, "held_out_sld": sld, "events": int(row["events"]),
                                 "threshold": threshold, "recall": float(row["recall"]),
                                 "fpr_hard_negative_test": fpr})
                logger.info("%s w%02d %s fold %d: fpr=%.5f", feature_set, window, model, fold, fpr)
                pd.DataFrame(rows).to_csv(out / "unseen_domains.csv", index=False)


# ----------------------------------------------------------------------------- figures
COLORS = {"v2": "#2a78d6", "graphtunnel": "#eb6834"}


def report(args) -> None:
    """Recall, FPR and PR-AUC of every main-task configuration, one dot each."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(args.output)
    (out / "figures").mkdir(exist_ok=True)
    results = pd.read_csv(out / "results.csv")
    results = results[results["task"] == "hardneg"].sort_values(["method", "feature_set", "window_seconds", "model"])
    print(results[["config", "method", "recall", "fpr", "precision", "f1", "pr_auc", "target_met",
                   "stream_median_ms"]].to_string(index=False))

    y = np.arange(len(results))
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.32 * len(results) + 1.6), sharey=True)
    for ax, (column, label) in zip(axes, (("recall", "recall"), ("fpr", "false positive rate"), ("pr_auc", "PR-AUC"))):
        for name, color in COLORS.items():
            rows = (results["method"] == name).to_numpy()
            ax.scatter(results.loc[rows, column], y[rows], s=36, color=color, label=name, zorder=3)
        if column == "fpr":
            ax.axvline(tvh.TARGET_FPR, color="#52514e", linewidth=0.8, linestyle="--")
        if column == "recall":
            ax.axvline(tvh.TARGET_RECALL, color="#52514e", linewidth=0.8, linestyle="--")
        ax.set_title(label, fontsize=10, loc="left")
        tvh._style(ax)
    axes[0].set_yticks(y, results["config"].str.replace("hardneg_", "", regex=False))
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Tunnel vs hard negative: GraphTunnel vs v2 features (TEST, dashed = target)", x=0.01, ha="left",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "figures" / "comparison.png", dpi=140)
    plt.close(fig)


def main(argv=None) -> int:
    global DEVICE
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["prepare", "run", "unseen", "report"])
    parser.add_argument("--benign", default="data/benign.json")
    parser.add_argument("--tunnel", default="data/tunnel.json")
    parser.add_argument("--hard-negative", default="data/hard_negative.json")
    parser.add_argument("--tunnel-slds", nargs="+", help="tunnel domains of the tunnel file, when the automatic choice does not fit")
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    parser.add_argument("--feature-sets", nargs="+", default=list(FEATURE_SETS), choices=list(FEATURE_SETS),
                        help="run/unseen: v2 per-query, v2 15 s window, GraphTunnel F1-F5, GraphTunnel F1-F8 (ablation)")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--output", default="outputs/experiment_20_tunnel_vs_hardneg_v3")
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args(argv)
    DEVICE = args.device
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    {"prepare": prepare, "run": run, "unseen": unseen, "report": report}[args.stage](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
