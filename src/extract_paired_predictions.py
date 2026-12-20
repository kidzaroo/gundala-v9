
import pandas as pd
import numpy as np

INPUT_FILE = "outputs/experiment_18_hardneg_in_training_v2/predictions.csv"
# INPUT_FILE = "lightgbm_predictions.csv"

WINDOWS = [0, 5, 10, 15, 30, 60]

COLUMNS = [
    "seed",
    "window_seconds",
    "event_id",
    "timestamp",
    "client_id",
    "sld",
    "traffic_category",
    "y_true",
    "y_pred"
]

# 1. Extract hard-benign observations in chunks
parts = []

for chunk in pd.read_csv(
    INPUT_FILE,
    usecols=COLUMNS,
    chunksize=100_000
):
    filtered = chunk[
        (chunk["traffic_category"] == "hard_negative") &
        (chunk["y_true"] == 0)
    ].copy()

    parts.append(filtered)

df = pd.concat(parts, ignore_index=True)

print("Hard-benign prediction rows:", len(df))
print("Available seeds:", sorted(df["seed"].unique()))
print("Available windows:", sorted(df["window_seconds"].unique()))

# 2. Validate identifiers and predictions
assert df["event_id"].notna().all()
assert df["sld"].notna().all()
assert df["y_pred"].isin([0, 1]).all()

assert not df.duplicated(
    ["seed", "window_seconds", "event_id"]
).any(), "Duplicate event identifiers detected"

cluster_results = []
validation_results = []

# 3. Pair predictions separately for each seed
for seed, run in df.groupby("seed"):

    print(f"\nProcessing seed {seed}")

    baseline = run[
        run["window_seconds"] == 0
    ].copy()

    if baseline.empty:
        raise ValueError(f"Missing baseline for seed {seed}")

    paired = baseline[
        ["event_id", "sld", "timestamp", "client_id", "y_pred"]
    ].rename(columns={"y_pred": "fp_w00"})

    baseline_ids = set(baseline["event_id"])

    for window in WINDOWS[1:]:

        current = run[
            run["window_seconds"] == window
        ].copy()

        current_ids = set(current["event_id"])
        matched_ids = baseline_ids & current_ids

        match_rate = (
            len(matched_ids) / len(baseline_ids) * 100
        )

        validation_results.append({
            "seed": seed,
            "window_seconds": window,
            "baseline_events": len(baseline_ids),
            "window_events": len(current_ids),
            "matched_events": len(matched_ids),
            "match_rate_pct": match_rate,
            "same_population": baseline_ids == current_ids
        })

        print(f"Window {window}s: {match_rate:.4f}% matched")

        if baseline_ids != current_ids:
            raise ValueError(
                f"Event population mismatch: "
                f"seed={seed}, window={window}"
            )

        paired = paired.merge(
            current[["event_id", "y_pred"]].rename(
                columns={
                    "y_pred": f"fp_w{window:02d}"
                }
            ),
            on="event_id",
            validate="one_to_one"
        )

    # 4. Aggregate paired outcomes by SLD
    prediction_cols = [
        f"fp_w{w:02d}" for w in WINDOWS
    ]

    grouped = paired.groupby("sld")

    stats = grouped[prediction_cols].sum()

    stats["n_queries"] = grouped.size()
    stats["seed"] = seed

    stats = stats.reset_index()
    cluster_results.append(stats)

# 5. Export compact datasets
clusters = pd.concat(cluster_results, ignore_index=True)

clusters.to_csv(
    "h1_cluster_statistics.csv",
    index=False
)

validation = pd.DataFrame(validation_results)

validation.to_csv(
    "h1_pairing_validation.csv",
    index=False
)

print("\nPairing validation:")
print(validation.to_string(index=False))

print("\nNumber of SLD clusters per seed:")
print(clusters.groupby("seed")["sld"].nunique())

print("\nCluster statistics exported successfully.")
