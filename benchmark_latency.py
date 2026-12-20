"""Detection latency of the saved XGBoost/LogReg pipelines and the Chen et al. LSTM.

torch and xgboost crash when they share a process on macOS, so each system runs alone::

    .venv/bin/python benchmark_latency.py --system saved
    .venv-lstm/bin/python benchmark_latency.py --system lstm
    .venv/bin/python benchmark_latency.py --system report

Unseen tools are the main evaluation. The regular test set is a case study: only sessions
that do not continue training traffic count as an onset.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from benchmark_saved import SCENARIOS, TOOL_SLD, tool_of
from src.data_loader import detect_format, iter_json_records, load_dataset, load_dns_file
from src.detection_latency import (
    assign_sessions,
    exclude_truncated_sessions,
    macro_by_tool,
    session_latency,
    summarize,
)
from src.domain_utils import configure_domain_extraction, get_registrable_domain, parse_domain
from src.evaluation import positive_class_proba, transform_before_classifier
from src.feature_extraction import add_event_features
from src.split import apply_manifest, deduplicate
from src.window_features import WINDOW_INPUT_COLUMNS, StreamingWindowFeatureExtractor, compute_window_features

logger = logging.getLogger("benchmark_latency")

GAPS = {"300": 300.0, "60": 60.0, "1800": 1800.0, "pair": None}
MAIN_GAP = "300"
PRIMARY_TUNNEL_SLD = "ggy666.tk"
LSTM_RUNS = "outputs/benchmark_lstm"
COMPUTE_PER_TOOL = 250  # 8 tools, 2000 events


def with_sld(frame: pd.DataFrame) -> pd.DataFrame:
    unique = frame["query"].unique()
    return frame.assign(sld=frame["query"].map(dict(zip(unique, map(get_registrable_domain, unique)))))


def read_rtt(path: str, encoding: str, positions: pd.Series) -> np.ndarray:
    """rtt per event, read apart from the loader so dedupe and event ids stay unchanged."""
    file = Path(path)
    values = {}
    for position, record, _ in iter_json_records(file, detect_format(file, encoding), encoding):
        if record is not None and record.get("rtt") is not None:
            values[position] = float(record["rtt"])
    return positions.map(values).to_numpy(dtype="float64")


def load_common(cfg: dict, generalization: str) -> dict:
    configure_domain_extraction(cfg["domain"]["include_private_suffixes"], cfg["domain"]["local_suffixes"])
    base, _, availability = load_dataset(cfg)
    base, _ = deduplicate(base)
    base = with_sld(base)
    raw, _ = load_dns_file(generalization, 1, "generalization", cfg["field_mapping"], fmt=cfg["input"]["format"],
                           encoding=cfg["input"]["encoding"], required_fields=cfg["validation"]["required_fields"])
    raw, _ = deduplicate(raw)
    raw = with_sld(raw).reset_index(drop=True)
    keep = raw["sld"].str.fullmatch(TOOL_SLD).to_numpy()
    tools = raw[keep].reset_index(drop=True)
    tools["tool"] = tool_of(tools["sld"])
    return {
        "base": base, "availability": availability, "raw": raw, "keep": keep, "tools": tools,
        "tool_rtt": read_rtt(generalization, cfg["input"]["encoding"], tools["source_line"]),
        "tunnel_gt_path": cfg["input"]["tunnel_path"], "encoding": cfg["input"]["encoding"],
    }


def test_split(common: dict, reference: Path) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    train, test = apply_manifest(common["base"], pd.read_csv(reference / "split_manifest.csv"))
    test = test[(test["label"] == 1) & (test["sld"] == PRIMARY_TUNNEL_SLD)].reset_index(drop=True)
    return train[train["label"] == 1], test, read_rtt(common["tunnel_gt_path"], common["encoding"], test["source_line"])


def sessions_table(events: pd.DataFrame, flags: np.ndarray, rtt: np.ndarray | None, compute_ms: float, tool,
                   earlier: pd.DataFrame | None = None, **labels) -> pd.DataFrame:
    parts = []
    for gap_name, gap in GAPS.items():
        sessions = assign_sessions(events, gap)
        order = sessions.index.to_numpy()
        table = session_latency(sessions, flags[order], None if rtt is None else rtt[order])
        if earlier is not None:
            table = exclude_truncated_sessions(table, earlier, gap)
        parts.append(table.assign(gap=gap_name))
    table = pd.concat(parts, ignore_index=True)
    table["tool"] = tool_of(table["sld"]) if tool is None else tool
    table["compute_ms"] = compute_ms
    table["L_detection"] = table["t_detect_offset"] + compute_ms / 1000
    return table.assign(**labels)


def check_generalization(path: str, scenario: str, system: str, tools: pd.Series, flags: np.ndarray) -> None:
    """The flags must equal the saved per-tool detections; a mismatch stops the run."""
    known = pd.read_csv(path)
    known = known[(known["scenario"] == scenario) & (known["system"] == system) & (known["tool"] != "__macro_mean__")]
    expected = known.set_index("tool")["detected"].sort_index()
    observed = pd.Series(flags).groupby(tools.to_numpy()).sum().sort_index()
    if not expected.equals(observed.astype(expected.dtype)):
        raise ValueError(f"{scenario}/{system}: detections differ from {path}\n{expected}\n{observed}")


def compute_sample(tools: pd.DataFrame) -> pd.DataFrame:
    """The earliest events of each tool in time order, so window state is complete at every step."""
    ordered = tools.sort_values(["timestamp", "event_id"], kind="mergesort")
    return ordered.groupby("tool", sort=False).head(COMPUTE_PER_TOOL)


def run_saved(common: dict, args) -> tuple[list, list]:
    events = add_event_features(common["raw"].drop(columns="sld"), common["availability"])
    tools, keep = common["tools"], common["keep"]
    sample = compute_sample(tools)
    tables, compute = [], []
    windows: dict[float, pd.DataFrame] = {}
    for scenario in args.scenarios:
        reference = Path(SCENARIOS[scenario])
        train, test, test_rtt = test_split(common, reference)
        for _, source in pd.read_csv(reference / "results.csv").iterrows():
            system, window = source["experiment_id"], float(source["window_seconds"])
            threshold = float(source["threshold"])
            directory = reference / "experiments" / system
            columns = json.loads((directory / "feature_schema.json").read_text())["input_feature_order"]
            pipeline = joblib.load(directory / "model_pipeline.joblib")
            frame = events
            if window:
                if window not in windows:
                    windows[window] = compute_window_features(events[WINDOW_INPUT_COLUMNS], window)
                frame = pd.concat([events, windows[window]], axis=1)
            X = frame.loc[keep, columns]
            flags = positive_class_proba(pipeline.named_steps["clf"], transform_before_classifier(pipeline, X)) >= threshold
            check_generalization(args.reference_saved, scenario, system, tools["tool"], flags)
            batch = pd.Series(flags, index=tools["event_id"].to_numpy())

            timing = measure_saved(sample, pipeline, columns, window, threshold, common["availability"], batch)
            compute.append({"scenario": scenario, "system": system, **timing})
            ms = timing["median_ms_per_event"]
            tables.append(sessions_table(tools, flags, common["tool_rtt"], ms, None,
                                         scope="tools", scenario=scenario, system=system))
            predictions = pd.read_csv(directory / "predictions.csv", usecols=["event_id", "y_pred"]).set_index("event_id")
            test_flags = predictions["y_pred"].reindex(test["event_id"]).to_numpy(dtype=int) == 1
            tables.append(sessions_table(test, test_flags, test_rtt, ms, "ggy666", earlier=train,
                                         scope="test", scenario=scenario, system=system))
            logger.info("%s / %s: %.2f ms per event, %d stream/batch differences", scenario, system, ms,
                        timing["stream_batch_differences"])
    return tables, compute


def measure_saved(sample: pd.DataFrame, pipeline, columns, window: float, threshold: float, availability,
                  batch: pd.Series) -> dict:
    """Process one event at a time on the streaming path; flags must equal the batch flags."""
    parse_domain.cache_clear()
    extractor = StreamingWindowFeatureExtractor(window) if window else None
    clf = pipeline.named_steps["clf"]
    raw = sample.drop(columns=["sld", "tool"])  # recomputed on the streaming path
    rows = [raw.iloc[[i]].reset_index(drop=True) for i in range(len(raw))]
    times, differences = [], 0
    for row in rows:
        start = time.perf_counter()
        features = add_event_features(row, availability)
        if extractor is not None:
            record = features.iloc[0]
            state = extractor.update(**{c: record[c] for c in WINDOW_INPUT_COLUMNS if c != "event_id"})
            features = pd.concat([features, pd.DataFrame([state])], axis=1)
        proba = positive_class_proba(clf, transform_before_classifier(pipeline, features[columns]))
        times.append(time.perf_counter() - start)
        differences += int(bool(proba[0] >= threshold) != bool(batch[row["event_id"].iloc[0]]))
    return {"device": "cpu", "n_events": len(times), "median_ms_per_event": float(np.median(times) * 1000),
            "p95_ms_per_event": float(np.quantile(times, 0.95) * 1000), "stream_batch_differences": differences}


def run_lstm(common: dict, args) -> tuple[list, list]:
    import torch

    from src.lstm_chen import ChenLSTM, encode, predict_proba, preprocess_fqdn, score_strings

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    tools = common["tools"]
    text = tools["query"].map(preprocess_fqdn).tolist()
    sample = compute_sample(tools)["query"].tolist()
    tables, compute = [], []
    for scenario in args.scenarios:
        run = Path(LSTM_RUNS) / scenario / "seed_42"
        info = json.loads((run / "run_info.json").read_text())
        model = ChenLSTM(len(info["vocab"]))
        model.load_state_dict(torch.load(run / "model.pt", map_location="cpu"))
        flags = score_strings(model, text, info["vocab"], device) >= info["threshold"]
        check_generalization(args.reference_lstm, scenario, "lstm", tools["tool"], flags)

        parse_domain.cache_clear()
        model.to("cpu")
        times = []
        for query in sample:
            start = time.perf_counter()
            predict_proba(model, encode([preprocess_fqdn(query)], info["vocab"]), "cpu")
            times.append(time.perf_counter() - start)
        ms = float(np.median(times) * 1000)
        compute.append({"scenario": scenario, "system": "lstm", "device": "cpu", "n_events": len(times),
                        "median_ms_per_event": ms, "p95_ms_per_event": float(np.quantile(times, 0.95) * 1000),
                        "stream_batch_differences": 0})

        # The LSTM reads only the query, so it can decide before the answer arrives: rtt stays out.
        tables.append(sessions_table(tools, flags, None, ms, None, scope="tools", scenario=scenario, system="lstm"))
        train, test, _ = test_split(common, Path(SCENARIOS[scenario]))
        predictions = pd.read_csv(run / "predictions.csv", usecols=["event_id", "y_pred"]).set_index("event_id")
        test_flags = predictions["y_pred"].reindex(test["event_id"]).to_numpy(dtype=int) == 1
        tables.append(sessions_table(test, test_flags, None, ms, "ggy666", earlier=train,
                                     scope="test", scenario=scenario, system="lstm"))
        logger.info("%s / lstm: %.2f ms per event", scenario, ms)
    return tables, compute


def false_alarm_table(out: Path) -> pd.DataFrame:
    """Latency is meaningless without false alarms: a system flagging everything has latency 0."""
    results = pd.read_csv(Path(LSTM_RUNS) / "results.csv")
    results = results[results["scope"] == "all"][["scenario", "system", "fp", "false_positive_rate"]]
    hard = pd.read_csv(Path(LSTM_RUNS) / "hard_negative.csv")
    hard = hard[hard["scope"] == "all"].rename(columns={"experiment_id": "system", "false_positive_rate": "fpr_hard_negative"})
    merged = results.rename(columns={"fp": "fp_test", "false_positive_rate": "fpr_test"}).merge(
        hard[["scenario", "system", "fpr_hard_negative"]], on=["scenario", "system"], how="left", validate="one_to_one")
    hours = {}
    for scenario, reference in SCENARIOS.items():
        manifest = pd.read_csv(Path(reference) / "split_manifest.csv", usecols=["subset", "label", "timestamp"])
        times = manifest.loc[(manifest["subset"] == "test") & (manifest["label"] == 0), "timestamp"]
        hours[scenario] = (times.max() - times.min()) / 3600
    merged["benign_test_hours"] = merged["scenario"].map(hours)
    merged["fp_per_hour_test"] = merged["fp_test"] / merged["benign_test_hours"]
    return merged


def write_report_tables(out: Path) -> None:
    sessions = pd.concat([pd.read_csv(out / f"session_latency_{name}.csv") for name in ("saved", "lstm")], ignore_index=True)
    sessions.to_csv(out / "session_latency.csv", index=False)
    compute = pd.concat([pd.read_csv(out / f"compute_ms_{name}.csv") for name in ("saved", "lstm")], ignore_index=True)
    compute.to_csv(out / "compute_ms.csv", index=False)

    keys = ["scope", "scenario", "system"]
    main = sessions[sessions["gap"].astype(str) == MAIN_GAP]
    per_tool = summarize(main[main["scope"] == "tools"], keys + ["tool"])
    per_tool.to_csv(out / "summary_by_tool.csv", index=False)
    summary = summarize(main, keys).merge(macro_by_tool(per_tool, keys), on=keys, how="left")
    summary = summary.merge(compute[["scenario", "system", "median_ms_per_event"]], on=["scenario", "system"], how="left")
    summary = summary.merge(false_alarm_table(out), on=["scenario", "system"], how="left", validate="many_to_one")
    summary.to_csv(out / "summary.csv", index=False)
    summarize(sessions, ["gap"] + keys).to_csv(out / "sensitivity.csv", index=False)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system", required=True, choices=["saved", "lstm", "report"])
    parser.add_argument("--output", default="outputs/detection_latency")
    parser.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS), default=list(SCENARIOS))
    parser.add_argument("--generalization", default="data/tunnel.json")
    parser.add_argument("--reference-saved", default=f"{LSTM_RUNS}/generalization_saved.csv")
    parser.add_argument("--reference-lstm", default=f"{LSTM_RUNS}/generalization.csv")
    parser.add_argument("--device", default=None, help="Device for scoring the LSTM; compute time is always CPU.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if args.system == "report":
        write_report_tables(out)
        print(f"Tables written to: {out}")
        return 0

    cfg = yaml.safe_load((Path(SCENARIOS[args.scenarios[0]]) / "config_used.yaml").read_text())
    common = load_common(cfg, args.generalization)
    tables, compute = (run_saved if args.system == "saved" else run_lstm)(common, args)
    pd.concat(tables, ignore_index=True).to_csv(out / f"session_latency_{args.system}.csv", index=False)
    pd.DataFrame(compute).to_csv(out / f"compute_ms_{args.system}.csv", index=False)
    print(f"Written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
