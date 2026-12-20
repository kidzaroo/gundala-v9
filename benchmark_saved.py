"""Recall of the saved XGBoost/LogReg pipelines on tunnel tools absent from their training data.

Runs without PyTorch: on macOS, torch and xgboost load different OpenMP runtimes and crash
when they share a process. Example::

    python benchmark_saved.py --output outputs/benchmark_lstm/generalization_saved.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from src.data_loader import load_dataset, load_dns_file
from src.domain_utils import configure_domain_extraction
from src.evaluation import positive_class_proba, transform_before_classifier
from src.feature_extraction import add_event_features
from src.split import deduplicate
from src.window_features import WINDOW_INPUT_COLUMNS, compute_window_features

logger = logging.getLogger("benchmark_saved")

SCENARIOS = {
    "none": "outputs/experiment_09_abl_none",
    "hard_only": "outputs/experiment_10_abl_hardonly",
    "general": "outputs/experiment_08_general_split",
}
TOOL_SLD = re.compile(r"^(iodine|dnsshell|ozymandns|cobaltstrike|dnscat|dns2tcp|dnsexfiltrator|det)-[a-z0-9]+\.com$")


def tool_of(slds: pd.Series) -> pd.Series:
    return slds.str.split("-").str[0]


def recall_rows(scenario: str, system: str, tools: np.ndarray, flags: np.ndarray, seed=None) -> list[dict]:
    """Recall per tool plus the unweighted mean, because tool sizes differ widely."""
    frame = pd.DataFrame({"tool": tools, "flag": np.asarray(flags, dtype=bool)})
    rows = [{"scenario": scenario, "system": system, "seed": seed, "tool": tool, "n_events": len(part),
             "detected": int(part["flag"].sum()), "recall": float(part["flag"].mean())}
            for tool, part in frame.groupby("tool")]
    rows.append({"scenario": scenario, "system": system, "seed": seed, "tool": "__macro_mean__",
                 "n_events": len(frame), "detected": int(frame["flag"].sum()),
                 "recall": float(np.mean([r["recall"] for r in rows]))})
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default="outputs/benchmark_lstm/generalization_saved.csv")
    parser.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS), default=list(SCENARIOS))
    parser.add_argument("--generalization", default="data/tunnel.json")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    references = {name: Path(SCENARIOS[name]) for name in args.scenarios}
    cfg = yaml.safe_load((references[args.scenarios[0]] / "config_used.yaml").read_text())
    configure_domain_extraction(cfg["domain"]["include_private_suffixes"], cfg["domain"]["local_suffixes"])
    _, _, availability = load_dataset(cfg)  # features must be built as for training
    raw, _ = load_dns_file(args.generalization, 1, "generalization", cfg["field_mapping"], fmt=cfg["input"]["format"],
                           encoding=cfg["input"]["encoding"], required_fields=cfg["validation"]["required_fields"])
    raw, _ = deduplicate(raw)
    events = add_event_features(raw, availability)
    # Windows use the complete capture; only events of the named tools are scored.
    windows = {float(w): compute_window_features(events[WINDOW_INPUT_COLUMNS], float(w)) for w in cfg["windows"]["sizes"]}
    keep = events["sld"].str.fullmatch(TOOL_SLD).to_numpy()
    tools = tool_of(events.loc[keep, "sld"]).to_numpy()
    logger.info("%d of %d events belong to named tools", int(keep.sum()), len(events))

    rows = []
    for scenario, reference in references.items():
        for _, source in pd.read_csv(reference / "results.csv").iterrows():
            directory = reference / "experiments" / source["experiment_id"]
            columns = json.loads((directory / "feature_schema.json").read_text())["input_feature_order"]
            frame = events
            if source["window_seconds"]:
                frame = pd.concat([events, windows[float(source["window_seconds"])]], axis=1)
            pipeline = joblib.load(directory / "model_pipeline.joblib")
            X = frame.loc[keep, columns]
            proba = positive_class_proba(pipeline.named_steps["clf"], transform_before_classifier(pipeline, X))
            rows += recall_rows(scenario, source["experiment_id"], tools, proba >= float(source["threshold"]),
                                int(source["random_seed"]))
            logger.info("Scored %s / %s", scenario, source["experiment_id"])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Written: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
