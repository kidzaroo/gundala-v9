"""Hard-negative set: benign traffic that detectors tend to flag.

Each manifest query has a ``role``. ``holdout`` events (the default) are never used for
fitting, threshold selection or tuning: each pipeline is fully fitted first and only then
scores them with the threshold chosen on TRAIN. ``train`` events are appended to the
training data as label 0, after the normal split, so the regular test set stays unchanged.
``final`` events are neither fitted nor scored here (window context only), so they stay
unseen until a model is chosen. A SLD may have only one role, so holdout scores measure
unseen domains.

Two inputs are needed because window features look at neighbouring events:

* ``stream_path``: the complete traffic file. All of it feeds the ``(src_ip, SLD)`` window
  history, so partially selected SLDs keep their real context.
* ``manifest_path``: CSV with one row per target query (``query``, ``category``, optional
  ``subcategory`` and ``role``). Other stream events are context only.

Every target event has true label 0, so a prediction of 0 is a true negative and a
prediction of 1 is a false positive. ``query_in_train``/``sld_in_train`` come from the
actual TRAIN split of the run, so scores can be read with and without memorised names.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .data_loader import load_dns_file
from .domain_utils import normalize_query
from .evaluation import positive_class_proba, transform_before_classifier
from .feature_extraction import add_event_features
from .split import deduplicate
from .window_features import WINDOW_INPUT_COLUMNS, compute_window_features

logger = logging.getLogger(__name__)

SUMMARY_COLUMNS = [
    "experiment_id", "model", "approach", "window_seconds", "threshold", "scope", "n_events", "tn", "fp",
    "false_positive_rate", "n_queries", "n_queries_with_fp", "n_slds", "n_slds_with_fp",
]
_GROUP_OUTPUTS = {
    "query": ["query", "sld", "category", "subcategory", "query_in_train", "sld_in_train"],
    "sld": ["sld", "category", "sld_in_train"],
    "category": ["category"],
}


@dataclass
class HardNegativeSet:
    """Prepared features of one stream plus the metadata of its target events."""

    events: pd.DataFrame
    target_mask: np.ndarray
    meta: pd.DataFrame
    windows: dict[Any, pd.DataFrame]
    report: dict
    train_mask: np.ndarray
    summaries: list[dict] = field(default_factory=list)


def load_manifest(path: str | Path) -> pd.DataFrame:
    """Read the target-query manifest; queries are normalised like the loader does."""
    manifest = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = {"query", "category"} - set(manifest.columns)
    if missing:
        raise ValueError(f"Hard-negative manifest {path} lacks columns: {sorted(missing)}")
    if "subcategory" not in manifest.columns:
        manifest["subcategory"] = manifest["category"]
    if "role" not in manifest.columns:
        manifest["role"] = "holdout"
    invalid = set(manifest["role"]) - {"train", "holdout", "final"}
    if invalid:
        raise ValueError(f"Hard-negative manifest {path} has invalid roles: {sorted(invalid)}")
    if not (manifest["role"] == "holdout").any():
        raise ValueError(f"Hard-negative manifest {path} has no holdout queries to evaluate.")
    manifest["query"] = manifest["query"].map(normalize_query)
    manifest = manifest[["query", "category", "subcategory", "role"]]
    if (manifest["query"] == "").any():
        raise ValueError(f"Hard-negative manifest {path} contains empty queries.")
    if manifest["query"].duplicated().any():
        dupes = manifest.loc[manifest["query"].duplicated(), "query"].head(5).tolist()
        raise ValueError(f"Hard-negative manifest {path} repeats queries, e.g. {dupes}")
    return manifest


def _window_task(window: float, events: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    return window, compute_window_features(events, window)


def prepare_hard_negative(
    cfg: Mapping[str, Any],
    availability: Mapping[str, bool],
    train_events: pd.DataFrame,
    windows: Sequence[float],
    n_jobs: int = 1,
) -> HardNegativeSet:
    """Load the stream, build features as for training, and mark the target events."""
    settings = cfg["hard_negative"]
    inp = cfg["input"]
    manifest = load_manifest(settings["manifest_path"])
    raw, rep = load_dns_file(
        settings["stream_path"], 0, "hard_negative", cfg["field_mapping"],
        fmt=inp["format"], encoding=inp["encoding"], required_fields=cfg["validation"]["required_fields"],
    )
    if rep.n_records_seen and rep.invalid_fraction > float(cfg["validation"]["max_invalid_fraction"]):
        raise ValueError(f"{settings['stream_path']}: {rep.invalid_fraction:.1%} of records are invalid.")
    dedup_report: dict = {"enabled": False}
    if cfg["dedupe"]["enabled"]:
        raw, dedup_report = deduplicate(raw)
        dedup_report["enabled"] = True

    known = set(raw["query"].unique())
    absent = sorted(set(manifest["query"]) - known)
    if absent:
        raise ValueError(
            f"{len(absent)} manifest queries are not in {settings['stream_path']}, e.g. {absent[:5]}. "
            "Manifest and stream do not belong together."
        )

    # dataset-level availability of TRAINING applies, so features are built the same way
    events = add_event_features(raw, availability)
    meta_all = events[["query", "sld"]].merge(manifest, on="query", how="left", validate="many_to_one")
    role_counts = meta_all.dropna(subset=["role"]).groupby("sld")["role"].nunique()
    shared = role_counts.index[role_counts > 1].tolist()
    if shared:
        raise ValueError(f"SLDs with more than one role, e.g. {sorted(shared)[:5]}")
    target_mask = (meta_all["role"] == "holdout").to_numpy()
    train_mask = (meta_all["role"] == "train").to_numpy()
    train_part = meta_all.loc[train_mask]
    meta = meta_all.loc[target_mask].reset_index(drop=True)
    meta["query_in_train"] = meta["query"].isin(set(train_events["query"]) | set(train_part["query"]))
    meta["sld_in_train"] = meta["sld"].isin(set(train_events["sld"]) | set(train_part["sld"]))

    window_frames: dict[Any, pd.DataFrame] = {}
    if windows:
        stream_in = events[WINDOW_INPUT_COLUMNS]
        outputs = Parallel(n_jobs=n_jobs)(delayed(_window_task)(w, stream_in) for w in windows)
        window_frames = dict(outputs)

    report = {
        "stream_path": str(settings["stream_path"]),
        "manifest_path": str(settings["manifest_path"]),
        "stream_validation": rep.to_dict(),
        "deduplication": dedup_report,
        "n_stream_events": int(len(events)),
        "n_target_events": int(target_mask.sum()),
        "n_train_events": int(train_mask.sum()),
        "n_train_queries": int(train_part["query"].nunique()),
        "n_train_slds": int(train_part["sld"].nunique()),
        "n_final_events": int((meta_all["role"] == "final").sum()),
        "n_context_events": int(meta_all["role"].isna().sum()),
        "n_target_queries": int(meta["query"].nunique()),
        "target_events_with_query_in_train": int(meta["query_in_train"].sum()),
        "target_events_with_sld_in_train": int(meta["sld_in_train"].sum()),
        "usage": "role=holdout is never used for fitting, threshold selection or tuning; "
                 "role=train is appended to TRAIN only",
        "window_policy": "history = complete stream, isolated from training events",
        "label_note": "label 0 is assumed from the domain category and is not threat-intel verified",
    }
    logger.info("Hard negatives: %d target events (%d queries) inside a stream of %d events",
                report["n_target_events"], report["n_target_queries"], report["n_stream_events"])
    return HardNegativeSet(events, target_mask, meta, window_frames, report, train_mask)


def _feature_frame(hn: HardNegativeSet, approach: str, window_seconds: float) -> pd.DataFrame:
    if approach == "sliding_window":
        return pd.concat([hn.events, hn.windows[window_seconds]], axis=1)
    return hn.events


def training_rows(hn: HardNegativeSet, approach: str, window_seconds: float, columns: Sequence[str]) -> pd.DataFrame:
    """Features of the ``role=train`` events; their windows use the complete stream too."""
    return _feature_frame(hn, approach, window_seconds).loc[hn.train_mask, list(columns)]


def _summary(frame: pd.DataFrame, scope: str, base: dict) -> dict:
    n, fp = len(frame), int(frame["y_pred"].sum())
    flagged = frame[frame["y_pred"] == 1]
    return {
        **base, "scope": scope, "n_events": n, "tn": n - fp, "fp": fp,
        "false_positive_rate": fp / n if n else float("nan"),
        "n_queries": int(frame["query"].nunique()), "n_queries_with_fp": int(flagged["query"].nunique()),
        "n_slds": int(frame["sld"].nunique()), "n_slds_with_fp": int(flagged["sld"].nunique()),
    }


def _group_table(scored: pd.DataFrame, level: str) -> pd.DataFrame:
    """One row per query/SLD/category; ``all_true_negative`` means no event was flagged."""
    table = scored.groupby(_GROUP_OUTPUTS[level], sort=False, dropna=False).agg(
        n_events=("y_pred", "size"), fp=("y_pred", "sum"),
        proba_mean=("proba_tunnel", "mean"), proba_max=("proba_tunnel", "max"),
    ).reset_index()
    table["tn"] = table["n_events"] - table["fp"]
    table["fp_rate"] = table["fp"] / table["n_events"]
    table["all_true_negative"] = table["fp"] == 0
    return table.sort_values(["fp", "n_events"], ascending=False)


def evaluate_hard_negative(
    hn: HardNegativeSet,
    pipeline: Any,
    columns: Sequence[str],
    threshold: float,
    *,
    experiment_id: str,
    model: str,
    approach: str,
    window_seconds: float,
    experiment_dir: Path,
) -> list[dict]:
    """Score the target events with a fitted pipeline and write the per-domain reports."""
    X = _feature_frame(hn, approach, window_seconds).loc[hn.target_mask, list(columns)]
    proba = positive_class_proba(pipeline.named_steps["clf"], transform_before_classifier(pipeline, X))

    scored = hn.meta.copy()
    scored["proba_tunnel"] = proba
    scored["y_pred"] = (proba >= threshold).astype(int)
    for level in _GROUP_OUTPUTS:
        _group_table(scored, level).to_csv(experiment_dir / f"hard_negative_by_{level}.csv", index=False)

    base = {"experiment_id": experiment_id, "model": model, "approach": approach,
            "window_seconds": window_seconds, "threshold": threshold}
    rows = [
        _summary(scored, "all", base),
        _summary(scored[~scored["query_in_train"]], "query_not_in_train", base),
        _summary(scored[~scored["sld_in_train"]], "sld_not_in_train", base),
    ]
    rows += [_summary(part, f"category:{name}", base) for name, part in scored.groupby("category", sort=True)]
    hn.summaries.extend(rows)
    return rows


def write_hard_negative_results(hn: HardNegativeSet, out: Path) -> pd.DataFrame:
    """Write the run-level table; rows are one experiment and one scope."""
    results = pd.DataFrame(hn.summaries, columns=SUMMARY_COLUMNS)
    results.to_csv(out / "hard_negative_results.csv", index=False)
    return results
