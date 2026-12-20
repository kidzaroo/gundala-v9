"""Tunnel vs hard-negative: LightGBM and Random Forest, per-query and 15 s window.

Two tasks share one train/test split of the tunnel events, so their feature importances
can be compared:

* ``hardneg``: tunnel (1) vs hard negative (0), the main task.
* ``benign``:  tunnel (1) vs ordinary benign (0), benign.json without the hard-negative rows.

Version 2: nothing depends on how a tunnel domain is named. Version 1 recognised tunnel rows and
tunnel tools by the lab pattern ``<tool>-<record type>.com``, which real traffic does not follow.

* Tunnel domains are the registrable domains of the tunnel capture that the benign capture never
  queried and that carry at least ``MIN_TUNNEL_SLD_EVENTS`` events (see :func:`tunnel_domains`),
  or exactly the ones given with ``--tunnel-slds``. ``prepare`` writes the list it used.
* Generalisation is measured per domain, not per tool: ``unseen`` holds out every tunnel domain
  once (group k-fold over SLDs) instead of leaving one named tool out.

Stages (each reads what the previous one wrote)::

    python tunnel_vs_hardneg_v2.py prepare  # load, per-query features, 15 s window -> features.parquet
    python tunnel_vs_hardneg_v2.py run      # split, train, evaluate, importance, processing time
    python tunnel_vs_hardneg_v2.py unseen   # recall on tunnel domains held out of training (main task)
    python tunnel_vs_hardneg_v2.py report   # figures from the saved tables
    python tunnel_vs_hardneg_v2.py external --external-tunnel data/tunnel-gt.json
                                            # saved models on a tunnel file that was never trained on

Existing project files are imported, never modified.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import zlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from src.config import DEFAULT_CONFIG
from src.data_loader import EVENT_COLUMNS, iter_json_records, make_event_id, normalize_record
from src.detection_latency import assign_sessions, session_latency
from src.domain_utils import get_registrable_domain, normalize_query, parse_domain
from src.evaluation import compute_metrics, positive_class_proba, transform_before_classifier
from src.feature_extraction import add_event_features
from src.feature_policy import resolve_feature_selection
from src.models import build_pipeline
from src.preprocessing import get_final_feature_names
from src.split import deduplicate, split_events
from src.validation import UNKNOWN_SRC
from src.window_features import (
    WINDOW_FEATURE_COLUMNS,
    WINDOW_INPUT_COLUMNS,
    StreamingWindowFeatureExtractor,
    compute_window_features,
)

logger = logging.getLogger("tunnel_vs_hardneg")

SEED = 42
WINDOW = 15  # seconds; 0 = per-query
MODELS = ("lightgbm", "random_forest")
TASKS = {"hardneg": "hard_negative", "benign": "benign"}  # task -> negative class
BENIGN_GROUP_PERCENT = 15  # share of ordinary (src_ip, SLD) groups of benign.json that is kept
TEST_SIZE, VALIDATION_SIZE = 0.30, 0.20
TARGET_FPR, TARGET_RECALL = 0.005, 0.95
STREAM_EVENTS_PER_CLASS = 1000
PERMUTATION_ROWS = 100_000

FIELD_MAPPING = DEFAULT_CONFIG["field_mapping"]
AVAILABILITY = {name: True for name in ("answers", "ttls", "aa", "tc", "rd", "ra", "rejected")}
BALANCING = {"method": "none", "sampling_strategy": "auto", "class_weight": "balanced"}
MODEL_PARAMS = {  # the project's config.yaml defaults; no tuning
    "lightgbm": {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 20,
                 "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8},
    "random_forest": {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 1},
}
# Every tunnel domain of the training capture happens to contain a hyphen, and these two features
# count it. They would teach the model the name of a lab domain, so they are left out.
SLD_NAME_FEATURES = ["hyphen_count", "hyphen_ratio"]
MIN_TUNNEL_SLD_EVENTS = 1000
UNSEEN_FOLDS = 5
META = ["event_id", "kind", "label", "timestamp", "src_ip", "sld", "query", "rtt"]


# ----------------------------------------------------------------------------- prepare
def read_events(path: str, source: str, keep=None, chunk_rows: int = 400_000) -> pd.DataFrame:
    """Zeek JSON lines -> the project's canonical event table, plus ``uid`` and ``rtt``."""
    file = Path(path)
    frames, rows = [], []

    def flush() -> None:
        if rows:
            frames.append(pd.DataFrame(rows, columns=EVENT_COLUMNS + ["uid", "rtt"]))
            rows.clear()

    for position, record, _ in iter_json_records(file, "jsonl"):
        if record is None or (keep is not None and not keep(record)):
            continue
        values, _ = normalize_record(record, FIELD_MAPPING, ("timestamp",))
        if values is None:
            continue
        values.update(event_id=make_event_id(source, position), label=0, source_file=file.name,
                      source_line=position, uid=record.get("uid"), rtt=record.get("rtt"))
        values["src_ip"] = values["src_ip"] or UNKNOWN_SRC
        rows.append(values)
        if len(rows) >= chunk_rows:
            flush()
    flush()
    events = pd.concat(frames, ignore_index=True)
    events["rtt"] = events["rtt"].astype("float64")
    return events


def featurize(events: pd.DataFrame) -> pd.DataFrame:
    """Dedupe, per-query features and the 15 s window features of one capture."""
    events, report = deduplicate(events)
    logger.info("dedupe: %s", report)
    events = add_event_features(events, AVAILABILITY)
    window = compute_window_features(events[WINDOW_INPUT_COLUMNS], WINDOW)
    return pd.concat([events, window], axis=1)


def tunnel_domains(queries: pd.Series, benign_slds: set, chosen=None) -> list[str]:
    """Registrable domains of a tunnel capture that count as tunnel.

    A tunnel capture also holds ordinary traffic of the tunnelling host (browser, NTP, update
    checks, reverse lookups, records without a query). Without ``chosen``, a domain is tunnel when
    it is a normal registrable domain, the benign capture never queried it and it carries at least
    ``MIN_TUNNEL_SLD_EVENTS`` events. Pass ``chosen`` when that rule does not fit the capture.
    """
    if chosen:
        return sorted(chosen)
    kinds = queries.map(lambda query: parse_domain(query).kind)
    events = queries[kinds == "registrable"].map(get_registrable_domain).value_counts()
    return sorted(sld for sld, n in events.items() if n >= MIN_TUNNEL_SLD_EVENTS and sld not in benign_slds)


def prepare(args) -> None:
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    selection = resolve_feature_selection("sliding_window")
    columns = META + selection.all_columns

    hard = read_events(args.hard_negative, "hard_negative")
    hard_keys = set(zip(hard["uid"], hard["timestamp"]))
    hard_slds = set(hard["query"].map(get_registrable_domain))
    del hard

    benign_slds = set()

    def keep_benign(record: dict) -> bool:
        """All traffic of the hard-negative SLDs (window context) plus a sample of whole groups."""
        sld = get_registrable_domain(normalize_query(record.get("query")))
        benign_slds.add(sld)
        group = f"{record.get('id.orig_h')}|{sld}".encode()
        return sld in hard_slds or zlib.crc32(group) % 100 < BENIGN_GROUP_PERCENT

    benign = featurize(read_events(args.benign, "benign", keep_benign))
    is_hard = pd.Series(list(zip(benign["uid"], benign["timestamp"])), index=benign.index).isin(hard_keys)
    group = (benign["src_ip"] + "|" + benign["sld"]).map(lambda g: zlib.crc32(g.encode()) % 100)
    benign["kind"] = np.where(is_hard, "hard_negative", np.where(group < BENIGN_GROUP_PERCENT, "benign", "context"))
    counts = {"benign_rows_kept": int(len(benign)), **benign["kind"].value_counts().to_dict()}
    benign = benign.loc[benign["kind"] != "context", columns]

    tunnel = read_events(args.tunnel, "tunnel")
    counts["tunnel_rows"] = int(len(tunnel))
    domains = tunnel_domains(tunnel["query"], benign_slds, args.tunnel_slds)
    slds = tunnel["query"].map(get_registrable_domain)
    is_tunnel = slds.isin(domains)
    counts["tunnel_rows_dropped"] = int((~is_tunnel).sum())
    counts["tunnel_slds_dropped"] = slds[~is_tunnel].value_counts().to_dict()
    counts["tunnel_slds"] = domains
    tunnel = featurize(tunnel[is_tunnel].reset_index(drop=True)).assign(kind="tunnel", label=1)
    counts["tunnel"] = int(len(tunnel))
    (out / "benign_slds.txt").write_text("\n".join(sorted(benign_slds)))

    table = pd.concat([benign, tunnel[columns]], ignore_index=True)
    table.to_parquet(out / "features.parquet", index=False)
    (out / "prepare_counts.json").write_text(json.dumps(counts, indent=2))
    logger.info("features.parquet: %s", counts)


# ----------------------------------------------------------------------------- run
def split_by_sld(table: pd.DataFrame) -> pd.Series:
    """``fit``/``val``/``test`` per event. A SLD is never on two sides (the project's ``group_sld``)."""
    events = table[["event_id", "query", "label"]]
    train, test = split_events(events, "group_sld", TEST_SIZE, SEED)
    _, val = split_events(train, "group_sld", VALIDATION_SIZE, SEED)
    subset = pd.Series("fit", index=table.index)
    subset[table["event_id"].isin(set(val["event_id"]))] = "val"
    subset[table["event_id"].isin(set(test["event_id"]))] = "test"
    return subset


def select_features(window: int, feature_set: str):
    exclude = SLD_NAME_FEATURES if feature_set == "query_only" else []
    return resolve_feature_selection("sliding_window" if window else "baseline", feature_set=feature_set,
                                     exclude=exclude)


def make_pipeline(model: str, selection, y: np.ndarray, n_jobs: int):
    counts = {0: int((y == 0).sum()), 1: int((y == 1).sum())}
    return build_pipeline(model, continuous=selection.continuous, binary=selection.binary,
                          categorical=selection.categorical, balancing=BALANCING, model_params=MODEL_PARAMS[model],
                          random_seed=SEED, n_jobs=n_jobs, train_class_counts=counts)


def score(pipeline, X: pd.DataFrame) -> np.ndarray:
    return positive_class_proba(pipeline.named_steps["clf"], transform_before_classifier(pipeline, X))


def threshold_for_fpr(y: np.ndarray, proba: np.ndarray, fpr: float) -> float:
    """Lowest threshold whose false positive rate on ``(y, proba)`` is at most ``fpr``."""
    negatives = np.sort(proba[y == 0])
    allowed = int(len(negatives) * fpr)
    return float(np.nextafter(negatives[-(allowed + 1)], np.inf))


def fit_and_threshold(model: str, selection, data: pd.DataFrame, subset: pd.Series, n_jobs: int):
    """Threshold from a model fitted without the validation SLDs, then the final fit on all of TRAIN.

    The threshold is 0.5 unless validation needs a higher one to stay within half of the target FPR;
    the half leaves a margin for the test SLDs.
    """
    columns = selection.all_columns
    y = data["label"].to_numpy()
    fit, val, train = (subset == "fit").to_numpy(), (subset == "val").to_numpy(), (subset != "test").to_numpy()
    inner = make_pipeline(model, selection, y[fit], n_jobs).fit(data.loc[fit, columns], y[fit])
    threshold = max(0.5, threshold_for_fpr(y[val], score(inner, data.loc[val, columns]), TARGET_FPR / 2))
    pipeline = make_pipeline(model, selection, y[train], n_jobs)
    start = time.perf_counter()
    pipeline.fit(data.loc[train, columns], y[train])
    return pipeline, threshold, time.perf_counter() - start


def importance_table(pipeline, selection, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    """Model importance (LightGBM: gain, Random Forest: impurity; both as shares) and permutation importance."""
    clf = pipeline.named_steps["clf"]
    native = (clf.booster_.feature_importance(importance_type="gain") if hasattr(clf, "booster_")
              else clf.feature_importances_)
    names = get_final_feature_names(pipeline, selection.continuous, selection.binary, selection.categorical)
    native = pd.Series(native / native.sum(), index=names)
    native = native.groupby(native.index.str.split("=").str[0]).sum()  # one-hot columns back to their feature
    sample = X.sample(min(PERMUTATION_ROWS, len(X)), random_state=SEED)
    permuted = permutation_importance(pipeline, sample, y[X.index.get_indexer(sample.index)], scoring="roc_auc",
                                      n_repeats=3, random_state=SEED)
    return pd.DataFrame({"feature": X.columns, "importance": native.reindex(X.columns).to_numpy(),
                         "permutation_auc_drop": permuted.importances_mean})


def stream_sample(args) -> pd.DataFrame:
    """The first events of each class in time order, as raw records, for the per-event timing."""
    def head(path: str, source: str, wanted) -> pd.DataFrame:
        seen = []

        def keep(record: dict) -> bool:
            ok = len(seen) < STREAM_EVENTS_PER_CLASS and wanted(record)
            if ok:
                seen.append(1)
            return ok
        return read_events(path, source, keep)

    domains = set(json.loads((Path(args.output) / "prepare_counts.json").read_text())["tunnel_slds"])

    def is_tunnel(record: dict) -> bool:
        return get_registrable_domain(normalize_query(record.get("query"))) in domains

    sample = pd.concat([head(args.hard_negative, "hard_negative", lambda record: True),
                        head(args.tunnel, "tunnel", is_tunnel)], ignore_index=True)
    return sample.sort_values("timestamp", kind="mergesort").reset_index(drop=True)


def stream_timing(pipeline, columns: list[str], window: int, sample: pd.DataFrame) -> dict:
    """One event at a time: per-query features, window update, then the model (one thread)."""
    clf = pipeline.named_steps["clf"]
    jobs = clf.get_params()["n_jobs"]
    clf.set_params(n_jobs=1)
    parse_domain.cache_clear()
    extractor = StreamingWindowFeatureExtractor(window) if window else None
    rows = [sample.iloc[[i]].reset_index(drop=True) for i in range(len(sample))]
    parts = []
    for row in rows:
        t0 = time.perf_counter()
        features = add_event_features(row, AVAILABILITY)
        t1 = time.perf_counter()
        if extractor is not None:
            record = features.iloc[0]
            state = extractor.update(**{c: record[c] for c in WINDOW_INPUT_COLUMNS if c != "event_id"})
            features = pd.concat([features, pd.DataFrame([state])], axis=1)
        t2 = time.perf_counter()
        score(pipeline, features[columns])
        parts.append((t1 - t0, t2 - t1, time.perf_counter() - t2))
    clf.set_params(n_jobs=jobs)
    ms = np.array(parts) * 1000
    total = ms.sum(axis=1)
    return {"stream_events": len(rows), "stream_median_ms": float(np.median(total)),
            "stream_p95_ms": float(np.quantile(total, 0.95)), "stream_p99_ms": float(np.quantile(total, 0.99)),
            "stream_features_median_ms": float(np.median(ms[:, 0])),
            "stream_window_median_ms": float(np.median(ms[:, 1])),
            "stream_model_median_ms": float(np.median(ms[:, 2]))}


def session_summary(tunnel: pd.DataFrame, flags: np.ndarray) -> dict:
    """Time from the first event of a tunnel session to its first alert (project definition, gap 300 s)."""
    sessions = assign_sessions(tunnel[["event_id", "src_ip", "sld", "timestamp"]].reset_index(drop=True), 300.0)
    table = session_latency(sessions, flags[sessions.index.to_numpy()])
    found = table[table["detected"]]
    return {"sessions": int(len(table)), "sessions_detected": int(len(found)),
            "detect_median_s": float(found["L_traffic"].median()), "detect_p95_s": float(found["L_traffic"].quantile(0.95)),
            "detect_max_s": float(found["L_traffic"].max()), "detect_median_event": float(found["k"].median()),
            "detect_max_event": float(found["k"].max())}


def evaluate(table, subset, task, window, model, feature_set, sample, args, out) -> dict:
    """One configuration: fit, test metrics, breakdowns, importance and timing."""
    name = f"{task}_w{window:02d}_{model}_{feature_set}"
    negative = TASKS[task]
    selection = select_features(window, feature_set)
    columns = selection.all_columns
    rows = table["kind"].isin(["tunnel", negative]).to_numpy()
    data, part = table[rows].reset_index(drop=True), subset[rows].reset_index(drop=True)
    pipeline, threshold, fit_seconds = fit_and_threshold(model, selection, data, part, args.n_jobs)
    joblib.dump(pipeline, out / "models" / f"{name}.joblib")

    test = data[part == "test"].reset_index(drop=True)
    y = test["label"].to_numpy()
    start = time.perf_counter()
    proba = score(pipeline, test[columns])
    batch_ms = (time.perf_counter() - start) * 1000 / len(test)
    flags = proba >= threshold
    metrics = compute_metrics(y, proba, threshold)
    at_target = proba >= threshold_for_fpr(y, proba, TARGET_FPR)  # best case: threshold read from the test set

    other = table[(table["kind"] == ("benign" if task == "hardneg" else "hard_negative")) & (subset == "test")]
    tunnel = test[y == 1].assign(detected=flags[y == 1])
    by_sld = tunnel.groupby("sld")["detected"].agg(events="size", recall="mean").reset_index()
    false_by_sld = (test[y == 0].assign(false_positive=flags[y == 0]).groupby("sld")["false_positive"]
                    .agg(events="size", false_positives="sum").reset_index())

    result = {
        "config": name, "task": task, "window_seconds": window, "model": model, "feature_set": feature_set,
        "n_features": len(columns), "threshold": threshold,
        "test_tunnel": int((y == 1).sum()), "test_negative": int((y == 0).sum()),
        "recall": metrics["recall"], "fpr": metrics["false_positive_rate"], "precision": metrics["precision"],
        "f1": metrics["f1"], "pr_auc": metrics["average_precision"], "roc_auc": metrics["roc_auc"],
        "fp": metrics["fp"], "fn": metrics["fn"],
        "target_met": bool(metrics["recall"] > TARGET_RECALL and metrics["false_positive_rate"] < TARGET_FPR),
        "recall_macro_by_sld": float(by_sld["recall"].mean()),
        "recall_at_fpr_0.5pct": float(at_target[y == 1].mean()),
        "fpr_other_negative": float((score(pipeline, other[columns]) >= threshold).mean()),
        "fit_seconds": fit_seconds, "batch_model_ms_per_event": batch_ms,
        **session_summary(tunnel, flags[y == 1]),
    }
    if task == "hardneg":
        result.update(stream_timing(pipeline, columns, window, sample))
    by_sld.insert(0, "config", name)
    false_by_sld.insert(0, "config", name)
    importance = importance_table(pipeline, selection, test[columns], y)
    importance.insert(0, "config", name)
    logger.info("%s: recall=%.4f fpr=%.5f f1=%.4f pr_auc=%.5f threshold=%.4f", name, result["recall"],
                result["fpr"], result["f1"], result["pr_auc"], threshold)
    return {"result": result, "by_sld": by_sld, "false_by_sld": false_by_sld, "importance": importance}


def feature_separation(table: pd.DataFrame, subset: pd.Series) -> pd.DataFrame:
    """Model-free view on TRAIN: class medians and the AUC of each feature used alone (0.5 = no signal)."""
    train = table[subset != "test"]
    selection = select_features(WINDOW, "all")
    kinds = {kind: train[train["kind"] == kind] for kind in ("tunnel", "hard_negative", "benign")}
    rows = []
    for feature in selection.continuous + selection.binary:
        row = {"feature": feature, **{f"median_{kind}": frame[feature].median() for kind, frame in kinds.items()}}
        for kind in ("hard_negative", "benign"):
            both = pd.concat([kinds["tunnel"][feature], kinds[kind][feature]])
            both = both.fillna(both.median())
            labels = np.r_[np.ones(len(kinds["tunnel"])), np.zeros(len(kinds[kind]))]
            row[f"auc_tunnel_vs_{kind}"] = float(roc_auc_score(labels, both)) if both.nunique() > 1 else 0.5
        rows.append(row)
    return pd.DataFrame(rows)


def run(args) -> None:
    out = Path(args.output)
    (out / "models").mkdir(exist_ok=True)
    table = pd.read_parquet(out / "features.parquet")
    subset = split_by_sld(table)
    table.assign(subset=subset)[["event_id", "kind", "sld", "subset"]].to_csv(out / "split_manifest.csv", index=False)
    pd.crosstab(table["kind"], subset).to_csv(out / "split_counts.csv")
    feature_separation(table, subset).to_csv(out / "feature_separation.csv", index=False)

    sample = stream_sample(args)
    configs = [(task, window, model, "query_only") for task in TASKS for window in (0, WINDOW) for model in MODELS]
    configs += [("hardneg", window, model, "all") for window in (0, WINDOW) for model in MODELS]  # ablation
    outputs = [evaluate(table, subset, *config, sample, args, out) for config in configs]
    pd.DataFrame([o["result"] for o in outputs]).to_csv(out / "results.csv", index=False)
    for key, file in (("by_sld", "recall_by_sld.csv"), ("false_by_sld", "false_positives_by_sld.csv"),
                      ("importance", "feature_importance.csv")):
        pd.concat([o[key] for o in outputs], ignore_index=True).to_csv(out / file, index=False)


# ----------------------------------------------------------------------------- unseen tunnel domains
def unseen(args) -> None:
    """Recall on tunnel domains that are absent from fitting and from the threshold choice (main task).

    The tunnel SLDs are divided into ``UNSEEN_FOLDS`` folds of similar size; each fold is held out
    once and all of its events are scored, so every tunnel domain is tested as a new domain. Hard
    negatives keep the split of ``run``: the false positive rate is again measured on unseen SLDs.
    Domains of one tunnel tool can land in different folds, so this is weaker than holding out a tool.
    """
    out = Path(args.output)
    table = pd.read_parquet(out / "features.parquet")
    manifest = pd.read_csv(out / "split_manifest.csv").set_index("event_id")["subset"]
    table = table[table["kind"].isin(["tunnel", "hard_negative"])].reset_index(drop=True)
    subset = manifest.reindex(table["event_id"]).reset_index(drop=True)
    is_tunnel = (table["kind"] == "tunnel").to_numpy()
    hard_test = table[(table["kind"] == "hard_negative") & (subset == "test")]
    tunnel_rows = np.flatnonzero(is_tunnel)
    folds = GroupKFold(n_splits=UNSEEN_FOLDS).split(tunnel_rows, groups=table.loc[is_tunnel, "sld"])
    held_out = [tunnel_rows[test] for _, test in folds]
    rows = []
    for window in (0, WINDOW):
        selection = select_features(window, "query_only")
        columns = selection.all_columns
        for model in MODELS:
            for fold, rows_held in enumerate(held_out):
                held = np.zeros(len(table), dtype=bool)
                held[rows_held] = True
                pipeline, threshold, _ = fit_and_threshold(model, selection, table[~held].reset_index(drop=True),
                                                           subset[~held].reset_index(drop=True), args.n_jobs)
                fpr = float((score(pipeline, hard_test[columns]) >= threshold).mean())
                flags = pd.Series(score(pipeline, table.loc[held, columns]) >= threshold)
                per_sld = flags.groupby(table.loc[held, "sld"].to_numpy()).agg(events="size", recall="mean")
                for sld, row in per_sld.iterrows():
                    rows.append({"window_seconds": window, "model": model, "fold": fold, "held_out_sld": sld,
                                 "events": int(row["events"]), "threshold": threshold, "recall": float(row["recall"]),
                                 "fpr_hard_negative_test": fpr})
                logger.info("w%02d %s fold %d: fpr=%.5f recall=%s", window, model, fold, fpr,
                            per_sld["recall"].round(4).to_dict())
                pd.DataFrame(rows).to_csv(out / "unseen_domains.csv", index=False)


# ----------------------------------------------------------------------------- external tunnel file
def external(args) -> None:
    """Recall of the saved main-task models on a tunnel capture that took no part in ``run``.

    Tunnel domains are chosen as in ``prepare`` (:func:`tunnel_domains`, against the benign SLDs that
    ``prepare`` saved); the other rows of the file are dropped.
    Models and thresholds are used as saved, so nothing is fitted or chosen on this file.
    """
    out = Path(args.output)
    events = read_events(args.external_tunnel, "external")
    benign_slds = set((out / "benign_slds.txt").read_text().split("\n"))
    domains = tunnel_domains(events["query"], benign_slds, args.tunnel_slds)
    is_tunnel = events["query"].map(get_registrable_domain).isin(domains)
    logger.info("%s: %d rows, %d on %s", args.external_tunnel, len(events), int(is_tunnel.sum()), domains)
    events = featurize(events[is_tunnel].reset_index(drop=True))

    results = pd.read_csv(out / "results.csv")
    rows, by_source = [], []
    for _, saved in results[results["task"] == "hardneg"].iterrows():
        columns = select_features(int(saved["window_seconds"]), saved["feature_set"]).all_columns
        pipeline = joblib.load(out / "models" / f"{saved['config']}.joblib")
        flags = score(pipeline, events[columns]) >= saved["threshold"]
        rows.append({"config": saved["config"], "threshold": saved["threshold"], "events": len(events),
                     "recall": float(flags.mean()), **session_summary(events, flags)})
        per_source = pd.Series(flags).groupby([events["sld"], events["src_ip"]]).agg(events="size", recall="mean")
        by_source.append(per_source.reset_index().assign(config=saved["config"]))
        logger.info("%s", rows[-1])
    name = Path(args.external_tunnel).stem
    pd.DataFrame(rows).to_csv(out / f"external_{name}.csv", index=False)
    pd.concat(by_source, ignore_index=True).to_csv(out / f"external_{name}_by_source.csv", index=False)


# ----------------------------------------------------------------------------- figures
SERIES = {"hardneg": ("tunnel vs hard negative", "#2a78d6"), "benign": ("tunnel vs benign", "#eb6834")}


def _style(ax) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=8, colors="#52514e")


def report(args) -> None:
    """Figures from the tables of ``run``: what separates tunnel from each kind of benign traffic."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(args.output)
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    importance = pd.read_csv(out / "feature_importance.csv")
    importance = importance[importance["config"].str.endswith("query_only")]
    importance[["task", "window", "model"]] = importance["config"].str.extract(r"^([a-z]+)_w(\d+)_(.+)_query_only$")

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, ((window, model), panel) in zip(axes.ravel(), importance.groupby(["window", "model"], sort=True)):
        wide = panel.pivot(index="feature", columns="task", values="importance").fillna(0.0)
        wide = wide.loc[wide.max(axis=1).sort_values().index[-12:]]
        y = np.arange(len(wide))
        for offset, task in ((0.2, "hardneg"), (-0.2, "benign")):
            ax.barh(y + offset, wide[task], height=0.36, color=SERIES[task][1], label=SERIES[task][0])
        ax.set_yticks(y, wide.index)
        ax.set_title(f"{model}, " + ("per-query" if window == "00" else f"{int(window)} s window"), fontsize=10,
                     loc="left")
        ax.set_xlabel("share of model importance", fontsize=8, color="#52514e")
        _style(ax)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Feature importance by task (top 12 per panel)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(figures / "feature_importance.png", dpi=140)
    plt.close(fig)

    separation = pd.read_csv(out / "feature_separation.csv").set_index("feature")
    strength = separation[["auc_tunnel_vs_hard_negative", "auc_tunnel_vs_benign"]]
    strength = strength.loc[(strength - 0.5).abs().max(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(8, 0.26 * len(strength) + 1.5))
    y = np.arange(len(strength))
    ax.hlines(y, strength.min(axis=1), strength.max(axis=1), color="#c9c8c2", linewidth=1)
    for task, column in (("hardneg", "auc_tunnel_vs_hard_negative"), ("benign", "auc_tunnel_vs_benign")):
        ax.scatter(strength[column], y, s=28, color=SERIES[task][1], label=SERIES[task][0], zorder=3)
    ax.axvline(0.5, color="#52514e", linewidth=0.8)
    ax.set_yticks(y, strength.index)
    ax.set_xlabel("AUC of the feature used alone (0.5 = no signal; below 0.5 = lower in tunnel)", fontsize=8,
                  color="#52514e")
    ax.set_title("Single-feature separation on TRAIN", fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(figures / "feature_separation.png", dpi=140)
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["prepare", "run", "unseen", "report", "external"])
    parser.add_argument("--benign", default="data/benign.json")
    parser.add_argument("--tunnel", default="data/tunnel.json")
    parser.add_argument("--hard-negative", default="data/hard_negative.json")
    parser.add_argument("--external-tunnel", help="tunnel file for the external stage")
    parser.add_argument("--tunnel-slds", nargs="+", help="tunnel domains of the tunnel file, when the automatic choice does not fit")
    parser.add_argument("--output", default="outputs/experiment_13_tunnel_vs_hardneg_v2")
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    {"prepare": prepare, "run": run, "unseen": unseen, "report": report, "external": external}[args.stage](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
