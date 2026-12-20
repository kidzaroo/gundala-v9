"""Learning curve of hard negatives in training: how much hard-negative data does the model need?

Only one thing changes: the share of the training hard-negative SLDs that is kept, 0, 10, 25, 50,
75 and 100 %. Everything else stays fixed:

* test set: the held-out SLDs of each fold, tunnel + benign + hard negative, never subsampled;
* model: LightGBM, 60 s window, query_only features, the hyperparameters of tunnel_vs_hardneg.py;
* other training data: ordinary benign and tunnel at 100 %;
* repeats: 5 folds, GroupKFold by SLD (per kind, see :func:`sld_folds`), so a domain is never on both sides.

Hard negatives are kept or dropped as whole SLDs, so a lower share means fewer hard-negative
domains (the share of rows kept is reported next to it). The subsets are nested: within a fold the
10 % SLDs are also in the 25 % set, and so on. The validation SLDs that set the threshold are part
of training and are subsampled the same way; at 0 % the threshold is set without hard negatives.

Reads features_multiwindow.parquet of ``hardneg_in_training.py prepare``::

    python hardneg_learning_curve.py run      # 5 folds x 6 shares -> results_by_fold.csv, false_positives_by_sld.csv, summary.*
    python hardneg_learning_curve.py report   # learning_curve_slide.png, learning_curve_backup.png, plateau check

Existing project files are imported, never modified.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

import hardneg_in_training as hit
import tunnel_vs_hardneg as tvh
from src.split import split_events

logger = logging.getLogger("hardneg_learning_curve")

SHARES = (0.0, 0.10, 0.25, 0.50, 0.75, 1.0)
FOLDS = 5
WINDOW = 60
MODEL = "lightgbm"
METRICS = ("recall", "fpr_hard_negative", "fpr_benign", "fpr", "precision", "f1", "f1_vs_hard_negative",
           "roc_auc", "pr_auc")
PLATEAU = (0.25, 1.0)  # shares compared in the plateau check of ``report``
BOOTSTRAP_REPS = 10_000


def sld_folds(table: pd.DataFrame) -> pd.Series:
    """Fold of every row: GroupKFold by SLD, run separately for the SLDs of each kind.

    One GroupKFold over all rows puts the largest benign SLD (about 750 k rows) alone in a fold
    without tunnel or hard negatives. An SLD with tunnel rows counts as tunnel, else with hard-negative
    rows as hard negative, else as benign, so a domain is still never on both sides.
    """
    kinds = table.groupby("sld")["kind"].agg(set)
    primary = kinds.map(lambda k: "tunnel" if "tunnel" in k else "hard_negative" if "hard_negative" in k else "benign")
    sld_fold = pd.Series(-1, index=kinds.index)
    for kind in ("tunnel", "hard_negative", "benign"):
        rows = table[table["sld"].map(primary) == kind]
        for fold, (_, test) in enumerate(GroupKFold(n_splits=FOLDS).split(rows, groups=rows["sld"])):
            sld_fold[rows["sld"].iloc[test].unique()] = fold
    return table["sld"].map(sld_fold)


def kept_hard_slds(slds: np.ndarray, share: float, seed: int) -> set:
    """The first ``share`` of the hard-negative SLDs in one random order per fold (nested subsets)."""
    order = np.random.default_rng(seed).permutation(np.sort(slds))
    return set(order[: int(round(share * len(order)))])


def run(args) -> None:
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    table = hit.load_window(Path(args.features), WINDOW)
    selection = tvh.select_features(WINDOW, hit.FEATURE_SET)
    columns = selection.all_columns
    folds = sld_folds(table).to_numpy()
    pd.crosstab(table["kind"], folds).to_csv(out / "fold_counts.csv")

    rows, by_sld = [], []  # by_sld: false positives of every negative test SLD
    for fold in range(FOLDS):
        train = table[folds != fold].reset_index(drop=True)
        test = table[folds == fold].reset_index(drop=True)
        counts = test["kind"].value_counts()
        assert all(counts.get(kind, 0) > 0 for kind in ("tunnel", "benign", "hard_negative")), counts
        y, kind = test["label"].to_numpy(), test["kind"].to_numpy()

        # fit/val split of TRAIN by SLD, fixed for every share of this fold
        _, val = split_events(train[["event_id", "query", "label"]], "group_sld", tvh.VALIDATION_SIZE, tvh.SEED)
        part = pd.Series("fit", index=train.index).mask(train["event_id"].isin(set(val["event_id"])), "val")

        is_hard = (train["kind"] == "hard_negative").to_numpy()
        hard_slds = train.loc[is_hard, "sld"].unique()
        for share in SHARES:
            kept = kept_hard_slds(hard_slds, share, tvh.SEED + fold)
            keep = ~is_hard | train["sld"].isin(kept).to_numpy()
            data, subset = train[keep].reset_index(drop=True), part[keep].reset_index(drop=True)
            pipeline, threshold, fit_seconds = tvh.fit_and_threshold(MODEL, selection, data, subset, args.n_jobs)
            proba = tvh.score(pipeline, test[columns])
            flags = proba >= threshold
            vs_hard = (kind == "tunnel") | (kind == "hard_negative")
            row = {"fold": fold, "share": share, "hard_negative_slds_train": len(kept),
                   "hard_negative_slds_available": len(hard_slds),
                   "hard_negative_rows_train": int((keep & is_hard).sum()),
                   "hard_negative_row_share": float((keep & is_hard).sum() / is_hard.sum()),
                   "test_tunnel": int(counts["tunnel"]), "test_benign": int(counts["benign"]),
                   "test_hard_negative": int(counts["hard_negative"]),
                   "threshold": threshold, "fit_seconds": fit_seconds, **hit.metrics(y, flags),
                   "roc_auc": float(roc_auc_score(y, proba)), "pr_auc": float(average_precision_score(y, proba)),
                   "fpr_benign": float(flags[kind == "benign"].mean()),
                   "fpr_hard_negative": float(flags[kind == "hard_negative"].mean()),
                   "f1_vs_hard_negative": hit.metrics(y[vs_hard], flags[vs_hard])["f1"]}
            rows.append(row)
            negative = y == 0
            by_sld.append(test.loc[negative, ["kind", "sld"]]
                          .assign(false_positive=flags[negative], score=proba[negative])
                          .groupby(["kind", "sld"]).agg(events=("false_positive", "size"),
                                                        false_positives=("false_positive", "sum"),
                                                        max_score=("score", "max")).reset_index()
                          .assign(fold=fold, share=share, threshold=threshold))
            pd.concat(by_sld, ignore_index=True).to_csv(out / "false_positives_by_sld.csv", index=False)
            logger.info("fold %d share %3.0f%% (%d SLDs, %.1f%% rows): recall=%.4f fpr_hn=%.5f fpr_benign=%.5f "
                        "f1=%.4f threshold=%.4f", fold, 100 * share, len(kept), 100 * row["hard_negative_row_share"],
                        row["recall"], row["fpr_hard_negative"], row["fpr_benign"], row["f1"], threshold)
            pd.DataFrame(rows).to_csv(out / "results_by_fold.csv", index=False)
        del train, test

    results = pd.DataFrame(rows)
    summary = summarize(results)
    summary.to_csv(out / "summary.csv", index=False)
    write_markdown(summary, out / "summary.md")


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation over the folds, per share."""
    stats = results.groupby("share")[list(METRICS) + ["hard_negative_row_share", "threshold"]].agg(["mean", "std"])
    stats.columns = [f"{metric}_{stat}" for metric, stat in stats.columns]
    return stats.reset_index()


def bootstrap_ci(values: np.ndarray, reps: int = BOOTSTRAP_REPS) -> tuple[float, float]:
    """Percentile 95 % CI of the mean, resampling the folds with replacement."""
    draws = np.random.default_rng(tvh.SEED).integers(0, len(values), (reps, len(values)))
    return tuple(np.percentile(values[draws].mean(axis=1), [2.5, 97.5]))


def plateau_check(results: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Low vs high share of the plateau: false positives, paired difference per fold, bootstrap CI."""
    results = results.assign(fp_hard_negative=(results["fpr_hard_negative"] * results["test_hard_negative"]).round(),
                             fpr_hard_negative_pp=100 * results["fpr_hard_negative"],
                             recall_pp=100 * results["recall"])
    low, high = (results[results["share"] == s].set_index("fold").sort_index() for s in PLATEAU)
    label_low, label_high = (f"{100 * s:.0f} %" for s in PLATEAU)
    measures = {"fp_hard_negative": "FP on hard negatives (count)", "fp": "FP on all negatives (count)",
                "fpr_hard_negative_pp": "FPR on hard negatives (%)", "recall_pp": "recall (%)"}
    rows = []
    lines = ["", f"## Plateau check: {label_low} vs {label_high} hard-negative SLDs", "",
             f"Same test set within each fold. Difference = {label_high} − {label_low}, paired by fold. "
             f"95 % CI: percentile bootstrap over the {FOLDS} fold differences ({BOOTSTRAP_REPS:,} resamples); "
             f"with {FOLDS} folds it has at most 126 distinct resamples and is coarse.", "",
             f"| measure | {label_low} (mean ± std) | {label_high} (mean ± std) | difference (mean) | 95 % CI "
             "| per-fold difference |", "|---|---:|---:|---:|---:|---|"]
    for column, name in measures.items():
        diff = (high[column] - low[column]).to_numpy()
        ci = bootstrap_ci(diff)
        rows.append({"measure": column, "low_share": PLATEAU[0], "high_share": PLATEAU[1],
                     "low_mean": low[column].mean(), "low_std": low[column].std(),
                     "high_mean": high[column].mean(), "high_std": high[column].std(),
                     "diff_mean": diff.mean(), "diff_ci_low": ci[0], "diff_ci_high": ci[1],
                     **{f"diff_fold{f}": d for f, d in enumerate(diff)}})
        digits = 0 if column.startswith("fp") and not column.endswith("pp") else 3
        fmt = lambda v: f"{v:,.{digits}f}"  # noqa: E731
        lines.append(f"| {name} | {fmt(low[column].mean())} ± {fmt(low[column].std())} "
                     f"| {fmt(high[column].mean())} ± {fmt(high[column].std())} | {diff.mean():+,.{max(digits, 1)}f} "
                     f"| [{ci[0]:+,.{max(digits, 1)}f}, {ci[1]:+,.{max(digits, 1)}f}] "
                     f"| {', '.join(f'{d:+,.{digits}f}' for d in diff)} |")
    hn_test = low["test_hard_negative"]
    lines += ["", f"What {label_low} stands for (training hard negatives, per fold; test fold excluded):", "",
              f"* SLDs: {low['hard_negative_slds_train'].mean():.0f} ± {low['hard_negative_slds_train'].std():.0f} "
              f"(range {low['hard_negative_slds_train'].min()}–{low['hard_negative_slds_train'].max()}) of "
              f"{low['hard_negative_slds_available'].mean():.0f} available",
              f"* rows: {low['hard_negative_rows_train'].mean():,.0f} ± {low['hard_negative_rows_train'].std():,.0f} "
              f"(range {low['hard_negative_rows_train'].min():,}–{low['hard_negative_rows_train'].max():,}), "
              f"{100 * low['hard_negative_row_share'].mean():.1f} ± {100 * low['hard_negative_row_share'].std():.1f} % "
              f"of the training hard-negative rows",
              f"* per fold (SLDs / rows): " + ", ".join(f"{s} / {r:,}" for s, r in
                                                       zip(low["hard_negative_slds_train"], low["hard_negative_rows_train"])),
              f"* test hard negatives per fold: {hn_test.mean():,.0f} ± {hn_test.std():,.0f} rows"]
    return pd.DataFrame(rows), lines


def write_markdown(summary: pd.DataFrame, path: Path, extra: list[str] = ()) -> None:
    def cell(row, metric):
        return f"{100 * row[f'{metric}_mean']:.3f} ± {100 * row[f'{metric}_std']:.3f}"

    shown = ("hard_negative_row_share", "recall", "fpr_hard_negative", "fpr_benign", "precision", "f1",
             "f1_vs_hard_negative", "pr_auc")
    lines = ["# Learning curve: share of hard-negative SLDs in training", "",
             f"LightGBM, {WINDOW} s window, {FOLDS} folds (GroupKFold by SLD). Test set fixed per fold: "
             "tunnel + benign + hard negative. Values in %, mean ± std over folds.", "",
             "| HN SLD share | " + " | ".join(shown) + " |", "|---:|" + "---:|" * len(shown)]
    for _, row in summary.iterrows():
        lines.append(f"| {100 * row['share']:.0f} | " + " | ".join(cell(row, m) for m in shown) + " |")
    path.write_text("\n".join(lines + list(extra)) + "\n")


def report(args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(args.output)
    results = pd.read_csv(out / "results_by_fold.csv")
    summary = summarize(results)
    check, lines = plateau_check(results)
    check.to_csv(out / "plateau_check.csv", index=False)
    write_markdown(summary, out / "summary.md", lines + ["", benign_note(results)])

    ink, grid, fold_color = "#52514e", "#e4e3df", "#a3a29c"
    blue, orange = "#2a78d6", "#eb6834"
    zoom = tuple(s for s in SHARES if s >= PLATEAU[0])

    def draw(ax, metric, title, color, shares=SHARES, ylabel="%"):
        """Mean in color; every fold as a thin grey line, since the folds and their test sets are fixed."""
        runs = results[results["share"].isin(shares)]
        for fold, part in runs.groupby("fold"):
            ax.plot(100 * part["share"], 100 * part[metric], color=fold_color, linewidth=0.9, marker="o",
                    markersize=2.5, zorder=2, label="single fold" if fold == 0 else None)
        part = summary[summary["share"].isin(shares)]
        x, mean = 100 * part["share"], 100 * part[f"{metric}_mean"]
        ax.plot(x, mean, color=color, linewidth=2.2, marker="o", markersize=5, zorder=4, label=f"mean of {FOLDS} folds")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xticks(x, [f"{v:.0f}" for v in x])
        ax.set_xlabel("hard-negative SLDs kept in training (%)", fontsize=8, color=ink)
        ax.set_ylabel(ylabel, fontsize=8, color=ink)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=8, colors=ink)
        return runs, x, mean

    def label_folds(ax, runs, metric, share, side):
        """Fold names at one end of the fold lines, nudged apart so they do not overlap."""
        end = runs[runs["share"] == share].sort_values(metric)
        low, high = ax.get_ylim()
        gap, last, x = 0.05 * (high - low), -np.inf, 100 * share
        for _, row in end.iterrows():
            y = max(100 * row[metric], last + gap, low + 0.6 * gap)
            ax.annotate(f"fold {int(row['fold'])}", (x, y), xytext=(8 if side == "right" else -8, 0),
                        textcoords="offset points", ha="left" if side == "right" else "right", va="center",
                        fontsize=7.5, color=ink)
            last = y

    # slide: FPR zoom + recall
    fig, (ax_fpr, ax_recall) = plt.subplots(1, 2, figsize=(12, 4.6))
    runs, x, mean = draw(ax_fpr, "fpr_hard_negative",
                         f"FPR on hard negatives, {100 * PLATEAU[0]:.0f}–100 % of hard-negative SLDs", orange, zoom,
                         "FPR (%)")
    ax_fpr.set_ylim(0, 100 * runs["fpr_hard_negative"].max() * 1.15)
    ax_fpr.set_xlim(x.min() - 4, x.max() + 12)
    for xi, m in zip(x, mean):
        ax_fpr.annotate(f"{m:.2f}", (xi, m), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=8,
                        color=ink)
    label_folds(ax_fpr, runs, "fpr_hard_negative", zoom[-1], "right")
    ax_fpr.legend(frameon=False, fontsize=8, loc="upper left")

    draw(ax_recall, "recall", "Recall on tunnel", blue, ylabel="recall (%)")
    ax_recall.set_ylim(99.0, 100.02)
    recall = 100 * results["recall"]
    ax_recall.text(0.03, 0.08, f"Every fold and share between {recall.min():.3f} and {recall.max():.3f} %\n"
                               f"(range {recall.max() - recall.min():.3f} points)", transform=ax_recall.transAxes,
                   fontsize=8, color=ink)
    fig.suptitle(f"Hard-negative learning curve, LightGBM, {WINDOW} s window, {FOLDS} folds by SLD",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "learning_curve_slide.png", dpi=160)
    plt.close(fig)

    # backup: full-range FPR, plus the ordinary-benign numbers as a note
    fig, ax = plt.subplots(figsize=(7, 4.6))
    runs, x, mean = draw(ax, "fpr_hard_negative", "FPR on hard negatives, all shares", orange, ylabel="FPR (%)")
    ax.set_xlim(-14, 104)
    ax.set_ylim(0, 100 * runs["fpr_hard_negative"].max() * 1.08)
    label_folds(ax, runs, "fpr_hard_negative", SHARES[0], "left")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    note = benign_note(results)
    fig.text(0.01, 0.01, note, fontsize=8, color=ink, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "learning_curve_backup.png", dpi=160)
    plt.close(fig)


def benign_note(results: pd.DataFrame) -> str:
    """False positives on ordinary benign, too few to chart."""
    fp = (results["fpr_benign"] * results["test_benign"]).round().groupby(results["share"]).agg(["sum", "max"])
    rest = fp.drop(index=0.0)
    return (f"Ordinary benign: {int(fp.loc[0.0, 'sum'])} false positives in total at 0 % "
            f"(all {FOLDS} test folds), {int(rest['sum'].min())}–{int(rest['sum'].max())} at every share from "
            f"{100 * rest.index.min():.0f} % (at most {int(rest['max'].max())} per fold) out of "
            f"{int(results.groupby('fold')['test_benign'].first().sum()):,} test events.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["run", "report"])
    parser.add_argument("--features", default="outputs/experiment_15_hardneg_in_training/features_multiwindow.parquet")
    parser.add_argument("--output", default="outputs/experiment_16_hardneg_learning_curve")
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    {"run": run, "report": report}[args.stage](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
