"""Which rows of data/hard_negative.json are hard negatives? Explicit rules and their validation.

``hard_negative.json`` was put together by domain category (DNSBL, CDN/cloud, tax portal, ISP
reverse DNS); ``src/hard_negative.py`` notes that label 0 "is assumed from the domain category".
This script replaces that assumption with rules that can be checked, per event. A hard negative
must be both:

1. **Benign** (gate; every rule must hold, otherwise the event goes to ``review``):

   * B1 ``not_tunnel_sld``: the SLD is none of the tunnel domains of the tunnel capture.
   * B2 ``sld_in_independent_capture``: the SLD also occurs in ``benign-gt.json``, a capture
     recorded separately from ``benign.json``. Without that evidence a person has to look.
   * B3 ``response_ok``: the query was not rejected and got no SERVFAIL/REFUSED answer
     (no answer recorded counts as ok: 63 % of the rows carry no rcode).

   The number of clients per SLD is reported (``sld_clients``) but is no gate: a DNSBL is queried
   by the one mail server, so "single client" does not separate tunnel from benign here.

2. **Hard**, i.e. it looks like tunnel traffic. One rule per feature on which tunnel lies above
   ordinary benign; a rule fires when the event is above the ``REFERENCE_QUANTILE`` (95 %) of
   ordinary benign events (``benign.json`` without the hard-negative rows), so by construction each
   rule alone fires on about 5 % of ordinary benign:

   * lexical (the query name): ``subdomain_length``, ``max_label_length``, ``subdomain_entropy``,
     ``digit_ratio``, ``longest_digit_run``, ``subdomain_num_labels``
   * behaviour (same ``src_ip`` and SLD, last 60 s): ``win_query_rate``, ``win_unique_subdomains``

   ``hardness`` = number of rules that fire. ``K`` = the smallest count that at most
   ``MAX_BENIGN_HARD`` (1 %) of ordinary benign events reach; it is computed, not chosen.

Labels per event: ``hard`` (gate passed, hardness >= K), ``borderline`` (gate passed,
1 <= hardness < K), ``easy`` (gate passed, hardness 0) and ``review`` (gate failed).

No rule uses a model or the domain category, so the validation below is independent of them:

* V1 calibration: share of ordinary benign and tunnel events in each label (benign <= 1 % hard by
  construction; tunnel should be mostly hard, otherwise the rules do not describe tunnel-likeness).
* V2 model check: experiment 16 at 0 % hard negatives in training (LightGBM, 60 s window) never saw a
  hard negative, and every hard-negative SLD is in exactly one test fold. Its false-positive rate
  should rise with the share of hard events of an SLD.
* V3 benign gate: how many events each gate rule removes, with the SLDs to inspect.
* V4 sensitivity: label counts with the reference quantile at 90 / 95 / 99 %.
* V5 manual audit: a stratified sample of queries to label by hand; ``validate`` reports agreement
  once the ``reviewer_label`` column is filled in.

Features come from features_multiwindow.parquet of ``hardneg_in_training.py prepare``: it holds every
row of hard_negative.json (checked) with window features computed on the complete benign stream,
and the ordinary benign and tunnel reference events. ::

    python hardneg_criteria.py label      # -> labels_by_event.parquet, labels_by_query.csv, labels_by_sld.csv,
                                          #    rules.json, audit_sample.csv
    python hardneg_criteria.py validate   # -> validation.md, validation_*.csv

Existing project files are imported, never modified.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

import tunnel_vs_hardneg as tvh
from src.domain_utils import get_registrable_domain, normalize_query

logger = logging.getLogger("hardneg_criteria")

LEXICAL = ["subdomain_length", "max_label_length", "subdomain_entropy", "digit_ratio", "longest_digit_run",
           "subdomain_num_labels"]
BEHAVIOUR = {"win_query_rate": "win_query_rate__w60", "win_unique_subdomains": "win_unique_subdomains__w60"}
HARD_FEATURES = LEXICAL + list(BEHAVIOUR)
REFERENCE_QUANTILE = 0.95
SENSITIVITY_QUANTILES = (0.90, 0.95, 0.99)
MAX_BENIGN_HARD = 0.01
BAD_RCODES = {"SERVFAIL", "REFUSED"}
GATE = ["not_tunnel_sld", "sld_in_independent_capture", "response_ok"]
AUDIT_PER_CELL = 20  # queries per (label, category) in the manual sample
LABELS = ["hard", "borderline", "easy", "review"]


# ----------------------------------------------------------------------------- rules
def thresholds(benign: pd.DataFrame, tunnel: pd.DataFrame, quantile: float) -> dict:
    """Per feature: the ordinary-benign quantile, only for features where tunnel lies above benign."""
    rules = {}
    for feature in HARD_FEATURES:
        if tunnel[feature].median() <= benign[feature].median():
            raise ValueError(f"{feature}: tunnel is not above benign; the rule direction would be wrong")
        rules[feature] = float(benign[feature].quantile(quantile))
    return rules


def hardness(frame: pd.DataFrame, rules: dict) -> pd.Series:
    return sum((frame[feature] > limit).astype(int) for feature, limit in rules.items())


def calibrate_k(benign_hardness: pd.Series) -> int:
    """Smallest k such that at most MAX_BENIGN_HARD of ordinary benign events have hardness >= k."""
    for k in range(1, len(HARD_FEATURES) + 1):
        if (benign_hardness >= k).mean() <= MAX_BENIGN_HARD:
            return k
    return len(HARD_FEATURES) + 1


def label(hard_score: pd.Series, gate_ok: pd.Series, k: int) -> pd.Series:
    tier = np.where(hard_score >= k, "hard", np.where(hard_score >= 1, "borderline", "easy"))
    return pd.Series(np.where(gate_ok, tier, "review"), index=hard_score.index)


def load_events(path: Path) -> dict[str, pd.DataFrame]:
    """Events per kind with the rule features under their plain names."""
    columns = ["event_id", "kind", "timestamp", "src_ip", "sld", "query", "rcode_cat", "rejected_flag"] + LEXICAL
    table = pd.read_parquet(path, columns=columns + list(BEHAVIOUR.values()))
    table = table.rename(columns={v: k for k, v in BEHAVIOUR.items()})
    return {kind: table[table["kind"] == kind].reset_index(drop=True) for kind in ("benign", "tunnel", "hard_negative")}


def slds_of(path: str) -> set:
    """Registrable domains queried in a Zeek JSON-lines file (only the ``query`` field is read)."""
    found = set()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                query = json.loads(line).get("query")
            except json.JSONDecodeError:
                continue
            if query:
                found.add(get_registrable_domain(normalize_query(query)))
    return found


# ----------------------------------------------------------------------------- label
def label_stage(args) -> None:
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    kinds = load_events(Path(args.features))
    benign, tunnel, events = kinds["benign"], kinds["tunnel"], kinds["hard_negative"]
    with open(args.hard_negative, encoding="utf-8") as handle:
        rows = sum(1 for _ in handle)
    if rows != len(events):
        raise ValueError(f"{args.hard_negative} has {rows} rows, the feature table {len(events)}: rebuild it")
    rules = thresholds(benign, tunnel, REFERENCE_QUANTILE)
    k = calibrate_k(hardness(benign, rules))

    independent = slds_of(args.independent_benign)
    events["sld_clients"] = events.groupby("sld")["src_ip"].transform("nunique")
    events["not_tunnel_sld"] = ~events["sld"].isin(set(tunnel["sld"]))
    events["sld_in_independent_capture"] = events["sld"].isin(independent)
    events["response_ok"] = (events["rejected_flag"] != 1) & ~events["rcode_cat"].isin(BAD_RCODES)
    for feature, limit in rules.items():
        events[f"rule_{feature}"] = events[feature] > limit
    events["hardness"] = hardness(events, rules)
    events["gate_ok"] = events[GATE].all(axis=1)
    events["label"] = label(events["hardness"], events["gate_ok"], k)

    manifest = pd.read_csv(args.manifest, usecols=["query", "category", "subcategory"])
    manifest["query"] = manifest["query"].map(normalize_query)
    events = events.merge(manifest.drop_duplicates("query"), on="query", how="left")  # for reporting only
    events.to_parquet(out / "labels_by_event.parquet", index=False)

    def per(key: str) -> pd.DataFrame:
        table = pd.crosstab(events[key], events["label"]).reindex(columns=LABELS, fill_value=0)
        table.insert(0, "events", table.sum(axis=1))
        table["hard_share"] = table["hard"] / table["events"]
        table["main_label"] = table[LABELS].idxmax(axis=1)
        first = events.groupby(key)[["sld", "category", "sld_clients"] + GATE].first()
        return table.join(first.drop(columns=[key], errors="ignore")).sort_values("events", ascending=False)

    queries = per("query")
    queries = queries.join(events.groupby("query")[LEXICAL].first())
    queries.reset_index().to_csv(out / "labels_by_query.csv", index=False)
    per("sld").reset_index().to_csv(out / "labels_by_sld.csv", index=False)

    (out / "rules.json").write_text(json.dumps({
        "reference_quantile": REFERENCE_QUANTILE, "thresholds": rules, "k": k, "max_benign_hard": MAX_BENIGN_HARD,
        "bad_rcodes": sorted(BAD_RCODES), "independent_capture": args.independent_benign,
        "tunnel_slds": sorted(set(tunnel["sld"])), "reference_events": {"benign": len(benign), "tunnel": len(tunnel)},
    }, indent=2))

    shuffled = queries.reset_index().assign(category=lambda q: q["category"].fillna("unknown"))
    shuffled = shuffled.sample(frac=1, random_state=tvh.SEED)
    sample = shuffled.groupby(["main_label", "category"]).head(AUDIT_PER_CELL)  # random sample per cell
    sample = sample[["query", "sld", "category", "main_label", "events", "hard_share", "sld_clients"]].assign(
        reviewer_label="", reviewer_note="").sample(frac=1, random_state=tvh.SEED)  # shuffled: label hidden from order
    sample.to_csv(out / "audit_sample.csv", index=False)
    logger.info("rules=%s k=%d labels(events)=%s", rules, k, events["label"].value_counts().to_dict())


# ----------------------------------------------------------------------------- validate
def md(frame: pd.DataFrame, index: bool = True) -> str:
    """Markdown table without the optional tabulate dependency."""
    frame = frame.reset_index() if index else frame
    cells = [[f"{v:.3f}" if isinstance(v, float) else str(v) for v in row] for row in frame.itertuples(index=False)]
    header = [str(c) for c in frame.columns]
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(row) + " |" for row in cells])


def label_shares(labels: pd.Series) -> pd.Series:
    return labels.value_counts(normalize=True).reindex(LABELS, fill_value=0.0)


def ungated(frame: pd.DataFrame, rules: dict, k: int) -> pd.Series:
    return label(hardness(frame, rules), pd.Series(True, index=frame.index), k)


def validate_stage(args) -> None:
    out = Path(args.output)
    events = pd.read_parquet(out / "labels_by_event.parquet")
    by_sld = pd.read_csv(out / "labels_by_sld.csv")
    spec = json.loads((out / "rules.json").read_text())
    rules, k = spec["thresholds"], spec["k"]
    kinds = load_events(Path(args.features))
    benign, tunnel = kinds["benign"], kinds["tunnel"]
    lines = ["# Hard-negative criteria: validation", "",
             f"Rules: hardness = number of features above the {100 * REFERENCE_QUANTILE:.0f} % quantile of ordinary "
             f"benign; hard = hardness >= {k} (of {len(rules)}). Thresholds: "
             + ", ".join(f"`{f}` > {v:g}" for f, v in rules.items()), ""]

    # V1 calibration on the reference sets
    calibration = pd.DataFrame({"ordinary benign": label_shares(ungated(benign, rules, k)),
                                "tunnel": label_shares(ungated(tunnel, rules, k)),
                                "hard_negative.json": label_shares(events["label"])})
    fires = pd.DataFrame({name: [(frame[f] > v).mean() for f, v in rules.items()]
                          for name, frame in (("ordinary benign", benign), ("tunnel", tunnel),
                                              ("hard_negative.json", events))}, index=list(rules))
    calibration.to_csv(out / "validation_calibration.csv")
    fires.to_csv(out / "validation_rule_rates.csv")
    lines += ["## V1 Calibration", "",
              "Share of events per label, % (benign and tunnel are not gated: the gate is about hard_negative.json):",
              "", md((100 * calibration).round(2)), "", "Share of events on which each rule fires, %:", "",
              md((100 * fires).round(2)), ""]

    # V2 independent model: experiment 16, 0 % hard negatives in training
    fp = pd.read_csv(args.model_fp)
    fp = fp[(fp["share"] == 0) & (fp["kind"] == "hard_negative")][["sld", "events", "false_positives"]]
    joined = by_sld.merge(fp.rename(columns={"events": "test_events"}), on="sld", how="inner")
    joined["fpr"] = joined["false_positives"] / joined["test_events"]
    rho, p_value = spearmanr(joined["hard_share"], joined["fpr"])
    joined["group"] = pd.cut(joined["hard_share"], [-0.01, 0.0, 0.5, 1.0],
                             labels=["no hard event", "<= 50 % hard", "> 50 % hard"])
    groups = joined.groupby("group", observed=False).agg(slds=("sld", "size"), events=("test_events", "sum"),
                                                         false_positives=("false_positives", "sum"))
    groups["fpr_%"] = 100 * groups["false_positives"] / groups["events"]
    groups["share_of_all_fp_%"] = 100 * groups["false_positives"] / groups["false_positives"].sum()
    joined.to_csv(out / "validation_model_fp_by_sld.csv", index=False)
    top = joined.sort_values("false_positives", ascending=False).head(12)
    lines += ["## V2 Independent model (experiment 16, 0 % hard negatives in training)", "",
              f"{len(joined)} of {len(by_sld)} SLDs matched. Spearman(hard share, FPR) per SLD = {rho:.3f} "
              f"(p = {p_value:.2g}).", "", md(groups.round(3)), "",
              "SLDs with most false positives:", "",
              md(top[["sld", "category", "events", "hard_share", "main_label", "false_positives", "fpr"]].round(3),
                 index=False), ""]

    # V3 benign gate
    gate = pd.DataFrame({rule: {"events_failing": int((~events[rule]).sum()),
                                "queries_failing": int(events.loc[~events[rule], "query"].nunique()),
                                "slds_failing": int(events.loc[~events[rule], "sld"].nunique())} for rule in GATE}).T
    review = by_sld[by_sld["review"] > 0].sort_values("review", ascending=False)
    review.to_csv(out / "validation_review_slds.csv", index=False)
    lines += ["## V3 Benign gate", "", md(gate), "",
              f"{len(review)} SLDs need review (validation_review_slds.csv). Largest:", "",
              md(review[["sld", "category", "events", "review", "sld_clients"] + GATE].head(10), index=False), ""]

    # V4 sensitivity of the reference quantile (k recomputed, and k kept)
    rows = {}
    for quantile in SENSITIVITY_QUANTILES:
        alt = thresholds(benign, tunnel, quantile)
        alt_k = calibrate_k(hardness(benign, alt))
        for name, kk in ((f"q={quantile:.2f}, k={alt_k} (recalibrated)", alt_k), (f"q={quantile:.2f}, k={k} (fixed)", k)):
            if quantile == REFERENCE_QUANTILE and "fixed" in name:
                continue
            rows[name] = {"benign_hard_%": 100 * (hardness(benign, alt) >= kk).mean(),
                          "tunnel_hard_%": 100 * (hardness(tunnel, alt) >= kk).mean(),
                          **label(hardness(events, alt), events["gate_ok"], kk).value_counts()
                          .reindex(LABELS, fill_value=0).to_dict()}
    sensitivity = pd.DataFrame(rows).T
    sensitivity.to_csv(out / "validation_sensitivity.csv")
    lines += ["## V4 Sensitivity (hard_negative.json events per label)", "", md(sensitivity.round(2)), ""]

    # V5 manual audit
    audit = pd.read_csv(out / "audit_sample.csv", keep_default_na=False)
    done = audit[audit["reviewer_label"] != ""]
    lines += ["## V5 Manual audit", ""]
    if len(done):
        agree = (done["reviewer_label"] == done["main_label"]).mean()
        kappa = cohen_kappa_score(done["main_label"], done["reviewer_label"])
        lines += [f"{len(done)} of {len(audit)} reviewed: agreement {100 * agree:.1f} %, Cohen's kappa {kappa:.3f}.", "",
                  md(pd.crosstab(done["main_label"], done["reviewer_label"])), ""]
    else:
        lines += [f"Not reviewed yet: fill `reviewer_label` ({', '.join(LABELS)}, or `malicious`) in "
                  f"audit_sample.csv ({len(audit)} queries) and run `validate` again.", ""]
    (out / "validation.md").write_text("\n".join(lines))
    logger.info("validation.md written")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["label", "validate"])
    parser.add_argument("--hard-negative", default="data/hard_negative.json")
    parser.add_argument("--independent-benign", default="data/benign-gt.json")
    parser.add_argument("--manifest", default="data/hard_negative_domains.csv", help="category per query, reporting only")
    parser.add_argument("--features", default="outputs/experiment_15_hardneg_in_training/features_multiwindow.parquet",
                        help="ordinary benign and tunnel reference events")
    parser.add_argument("--model-fp", default="outputs/experiment_16_hardneg_learning_curve/rerun_fp_by_sld/"
                                              "false_positives_by_sld.csv")
    parser.add_argument("--output", default="outputs/experiment_17_hardneg_criteria")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    {"label": label_stage, "validate": validate_stage}[args.stage](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
