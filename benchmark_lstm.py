"""Benchmark the Chen et al. (2021) LSTM against the saved XGBoost/LogReg experiments.

Each scenario reuses a finished experiment directory: its config, split manifest,
hard-negative manifest and predictions. ``benchmark_saved.py`` scores the saved pipelines on
the unseen tools in a separate process. Example::

    python benchmark_lstm.py --output outputs/benchmark_lstm
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from benchmark_saved import SCENARIOS, TOOL_SLD, recall_rows, tool_of
from src.data_loader import load_dataset, load_dns_file
from src.domain_utils import configure_domain_extraction, get_registrable_domain, get_subdomain, parse_domain
from src.evaluation import compute_metrics, dump_json
from src.hard_negative import _summary, prepare_hard_negative
from src.lstm_chen import (
    MAX_LEN,
    ChenLSTM,
    build_vocab,
    encode,
    f1_threshold,
    grouped_filter,
    predict_proba,
    preprocess_fqdn,
    score_strings,
    train_lstm,
)
from src.split import apply_manifest, deduplicate

logger = logging.getLogger("benchmark_lstm")

PRIMARY_TUNNEL_SLD = "ggy666.tk"
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision",
           "false_positive_rate", "tn", "fp", "fn", "tp", "threshold"]


def map_unique(values: pd.Series, fn) -> np.ndarray:
    """Apply a pure string function once per distinct value."""
    unique = values.unique()
    return values.map(dict(zip(unique, map(fn, unique)))).to_numpy()


def metric_row(y: np.ndarray, proba: np.ndarray, threshold: float, flags: np.ndarray | None = None) -> dict:
    """Project metrics; filtered systems give hard decisions, so AUC and AP stay undefined."""
    if flags is None:
        row = compute_metrics(y, proba, threshold)
        return {k: row[k] for k in METRICS}
    row = compute_metrics(y, flags.astype(float), 0.5)
    return {**{k: row[k] for k in METRICS}, "roc_auc": float("nan"), "average_precision": float("nan"),
            "threshold": threshold}


def clean_mask(events: pd.DataFrame) -> np.ndarray:
    """Benign events with a subdomain, and tunnel events of the one real tunnel domain."""
    benign = (events["label"].to_numpy() == 0) & (events["lstm_text"].to_numpy() != "")
    tunnel = (events["label"].to_numpy() == 1) & (events["sld"].to_numpy() == PRIMARY_TUNNEL_SLD)
    return benign | tunnel


def sample_training_fqdns(fit: pd.DataFrame, train_size: int, seed: int) -> pd.DataFrame:
    """Balanced distinct FQDNs as in the paper; every role=train hard negative is kept."""
    rng = np.random.default_rng(seed)
    per_class = train_size // 2
    distinct = fit.drop_duplicates(["query", "label"])
    tunnel = distinct[distinct["label"] == 1]
    tunnel = tunnel.iloc[rng.permutation(len(tunnel))[:per_class]]
    benign = distinct[distinct["label"] == 0]
    required = benign[benign["hard_negative"]]
    other = benign[~benign["hard_negative"]]
    other = other.iloc[rng.permutation(len(other))[:max(per_class - len(required), 0)]]
    return pd.concat([tunnel, required, other], ignore_index=True)


def saved_rows(scenario: str, reference: Path, test: pd.DataFrame) -> list[dict]:
    """Re-score the saved predictions per scope; a mismatch with results.csv stops the run."""
    clean = clean_mask(test)
    y = test["label"].to_numpy()
    rows = []
    for _, source in pd.read_csv(reference / "results.csv").iterrows():
        predictions = pd.read_csv(reference / "experiments" / source["experiment_id"] / "predictions.csv")
        aligned = predictions.set_index("event_id").reindex(test["event_id"])
        if aligned["y_pred"].isna().any():
            raise ValueError(f"{source['experiment_id']}: predictions do not match the test split")
        flags, proba = aligned["y_pred"].to_numpy(int), aligned["proba_tunnel"].to_numpy()
        matrix = tuple(int(v) for v in confusion_matrix(y, flags, labels=[0, 1]).ravel())
        if matrix != (source["tn"], source["fp"], source["fn"], source["tp"]):
            raise ValueError(f"{source['experiment_id']}: confusion matrix differs from results.csv")
        base = {"scenario": scenario, "system": source["experiment_id"], "seed": source["random_seed"],
                "inference_ms_per_event": source["inference_ms_per_event"],
                "batch_end_to_end_ms_per_event": source["batch_end_to_end_ms_per_event"]}
        threshold = float(source["threshold"])
        rows.append({**base, "scope": "all", **metric_row(y, proba, threshold)})
        rows.append({**base, "scope": "clean", **metric_row(y[clean], proba[clean], threshold)})
    return rows


def measure_latency(queries: np.ndarray, model: ChenLSTM, vocab: dict, device: str) -> dict:
    """Parse, encode and score without the distinct-string shortcut, as for unseen traffic."""
    parse_domain.cache_clear()
    start = time.perf_counter()
    X = encode([get_subdomain(q).replace(".", "") for q in queries], vocab)
    prepared = time.perf_counter()
    predict_proba(model, X, device)
    finished = time.perf_counter()
    return {"device": device, "n_events": len(queries),
            "preprocess_ms_per_event": (prepared - start) * 1000 / len(queries),
            "model_ms_per_event": (finished - prepared) * 1000 / len(queries),
            "end_to_end_ms_per_event": (finished - start) * 1000 / len(queries)}


def run_seed(scenario, reference, cfg, base, availability, tools, seed, args, out: Path) -> dict:
    device = args.device
    train_raw, test_raw = apply_manifest(base, pd.read_csv(reference / "split_manifest.csv"))
    hn = prepare_hard_negative(cfg, availability, train_raw, [], 1)
    stream = hn.events[["query", "sld", "src_ip", "timestamp"]].copy()
    stream["lstm_text"] = map_unique(stream["query"], preprocess_fqdn)
    extra = stream.loc[hn.train_mask].assign(label=0, hard_negative=True)
    columns = ["query", "sld", "lstm_text", "label", "hard_negative"]
    train = pd.concat([train_raw.assign(hard_negative=False)[columns], extra[columns]], ignore_index=True)

    # Same validation rows as the saved experiments: same order, seed, size and stratification.
    y = train["label"].to_numpy()
    fit_idx, val_idx = train_test_split(np.arange(len(y)), test_size=cfg["threshold"]["validation_size"],
                                        random_state=cfg["random_seed"], stratify=y, shuffle=True)
    sample = sample_training_fqdns(train.iloc[fit_idx], args.train_size, seed)
    vocab = build_vocab(sample["lstm_text"].tolist())
    val_text, y_val = train["lstm_text"].to_numpy()[val_idx], y[val_idx]

    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    model, log = train_lstm(encode(sample["lstm_text"].tolist(), vocab), sample["label"].to_numpy(), len(vocab),
                            val_text, y_val, vocab, epochs=args.epochs, batch_size=args.batch_size,
                            seed=seed, device=device)
    train_seconds = time.perf_counter() - started
    pd.DataFrame(log).to_csv(out / "training_log.csv", index=False)
    threshold, val_f1 = f1_threshold(y_val, score_strings(model, val_text, vocab, device))
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out / "model.pt")
    dump_json({"scenario": scenario, "seed": seed, "device": device, "train_seconds": train_seconds,
               "max_len": MAX_LEN, "vocab": vocab, "threshold": threshold, "validation_f1": val_f1,
               "n_train_tunnel": int((sample["label"] == 1).sum()), "n_train_benign": int((sample["label"] == 0).sum()),
               "n_train_benign_nonempty": int(((sample["label"] == 0) & (sample["lstm_text"] != "")).sum()),
               "n_train_hard_negative": int(sample["hard_negative"].sum()),
               "n_validation": int(len(val_idx))}, out / "run_info.json")

    # Regular test set -------------------------------------------------------------------------
    y_test = test_raw["label"].to_numpy()
    proba = score_strings(model, test_raw["lstm_text"].tolist(), vocab, device)
    after_group, after_white = grouped_filter(test_raw, proba >= threshold)
    pd.DataFrame({"event_id": test_raw["event_id"], "y_true": y_test, "proba_tunnel": proba,
                  "y_pred": (proba >= threshold).astype(int), "after_group": after_group.astype(int),
                  "after_whitelist": after_white.astype(int)}).to_csv(out / "predictions.csv", index=False)
    clean = clean_mask(test_raw)
    results = []
    for name, thr, flags in (("lstm", threshold, None), ("lstm_thr05", 0.5, None),
                             ("lstm_group", threshold, after_group), ("lstm_group_whitelist", threshold, after_white)):
        common = {"scenario": scenario, "system": name, "seed": seed}
        results.append({**common, "scope": "all", **metric_row(y_test, proba, thr, flags)})
        results.append({**common, "scope": "clean",
                        **metric_row(y_test[clean], proba[clean], thr, None if flags is None else flags[clean])})

    # Hard-negative holdout: the filter sees the complete stream, only role=holdout is scored ----
    stream_proba = score_strings(model, stream["lstm_text"].tolist(), vocab, device)
    stream_group, stream_white = grouped_filter(stream, stream_proba >= threshold)
    hn_rows = []
    for name, flags in (("lstm", stream_proba >= threshold), ("lstm_thr05", stream_proba >= 0.5),
                        ("lstm_group", stream_group), ("lstm_group_whitelist", stream_white)):
        scored = hn.meta.copy()
        scored["y_pred"] = flags[hn.target_mask].astype(int)
        common = {"scenario": scenario, "experiment_id": name, "model": "lstm", "approach": "chen2021",
                  "window_seconds": 0, "threshold": 0.5 if name == "lstm_thr05" else threshold, "seed": seed}
        hn_rows.append(_summary(scored, "all", common))
        hn_rows.append(_summary(scored[~scored["query_in_train"]], "query_not_in_train", common))
        hn_rows.append(_summary(scored[~scored["sld_in_train"]], "sld_not_in_train", common))
        hn_rows += [_summary(part, f"category:{cat}", common) for cat, part in scored.groupby("category", sort=True)]

    # Unseen tools ---------------------------------------------------------------------------------
    tool_proba = score_strings(model, tools["lstm_text"].tolist(), vocab, device)
    tool_group, tool_white = grouped_filter(tools, tool_proba >= threshold)
    generalization = []
    for name, flags in (("lstm", tool_proba >= threshold), ("lstm_thr05", tool_proba >= 0.5),
                        ("lstm_group", tool_group), ("lstm_group_whitelist", tool_white)):
        generalization += recall_rows(scenario, name, tools["tool"].to_numpy(), flags, seed)

    queries = test_raw["query"].sample(min(args.latency_events, len(test_raw)), random_state=seed).to_numpy()
    latency = [{"scenario": scenario, "seed": seed, **measure_latency(queries, model, vocab, d)}
               for d in dict.fromkeys(["cpu", device])]
    return {"results": results, "hard_negative": hn_rows, "generalization": generalization, "latency": latency}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default="outputs/benchmark_lstm")
    parser.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS), default=list(SCENARIOS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train-size", type=int, default=300_000, help="Balanced distinct FQDNs (paper: 300K).")
    parser.add_argument("--latency-events", type=int, default=50_000)
    parser.add_argument("--generalization", default="data/tunnel.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    out = Path(args.output)
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        print(f"ERROR: {out} is not empty; choose a new --output or pass --overwrite.", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)

    references = {name: Path(SCENARIOS[name]) for name in args.scenarios}
    configs = {name: yaml.safe_load((path / "config_used.yaml").read_text()) for name, path in references.items()}
    first = configs[args.scenarios[0]]
    configure_domain_extraction(first["domain"]["include_private_suffixes"], first["domain"]["local_suffixes"])
    base, _, availability = load_dataset(first)
    base, _ = deduplicate(base)
    base["sld"] = map_unique(base["query"], get_registrable_domain)
    base["lstm_text"] = map_unique(base["query"], preprocess_fqdn)

    tools, _ = load_dns_file(args.generalization, 1, "generalization", first["field_mapping"],
                             fmt=first["input"]["format"], encoding=first["input"]["encoding"],
                             required_fields=first["validation"]["required_fields"])
    tools, _ = deduplicate(tools)
    tools["sld"] = map_unique(tools["query"], get_registrable_domain)
    tools = tools[tools["sld"].str.fullmatch(TOOL_SLD)].reset_index(drop=True)
    tools["tool"] = tool_of(tools["sld"])
    tools["lstm_text"] = map_unique(tools["query"], preprocess_fqdn)

    tables = {"results": [], "hard_negative": [], "generalization": [], "latency": []}
    for scenario, reference in references.items():
        cfg = configs[scenario]
        if cfg["input"] != first["input"]:
            raise ValueError(f"{scenario} uses different input files")
        _, test_raw = apply_manifest(base, pd.read_csv(reference / "split_manifest.csv"))
        tables["results"] += saved_rows(scenario, reference, test_raw)
        saved_hn = pd.read_csv(reference / "hard_negative_results.csv").assign(scenario=scenario, seed=cfg["random_seed"])
        tables["hard_negative"] += saved_hn.to_dict("records")
        for seed in args.seeds:
            logger.info("Scenario %s, seed %d", scenario, seed)
            part = run_seed(scenario, reference, cfg, base, availability, tools, seed, args,
                            out / scenario / f"seed_{seed}")
            for key, rows in part.items():
                tables[key] += rows
            for key, rows in tables.items():  # keep finished work if a later scenario fails
                pd.DataFrame(rows).to_csv(out / f"{key}.csv", index=False)
    print(f"Artefacts written to: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
