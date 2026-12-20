"""Distribusi Shannon entropy (dan panjang) query DNS: benign vs tunnel vs hard-negative."""
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import numpy as np

from src.domain_utils import normalize_query
from src.feature_extraction import shannon_entropy

DATASETS = {  # urutan = urutan legenda & lapisan (benign paling belakang)
    "benign": "data/benign-gt.json",
    "hard-negative": "data/hard_negative.json",
    "tunnel": "data/tunnel-gt.json",
}
COLORS = {"benign": "#2a78d6", "tunnel": "#d6402a", "hard-negative": "#e0a020"}
OUT = Path("outputs/entropy_distribution")
BIN = 0.1  # lebar bin entropi (bit)

try:
    import orjson
    loads = orjson.loads
except ImportError:
    loads = json.loads


def scan(path):
    """Kembalikan (Counter bin-entropi, Counter panjang, array entropi); query kosong dibuang."""
    ent_bins, lens = Counter(), Counter()
    ents = []
    with open(path, "rb") as f:
        for line in f:
            try:
                q = normalize_query(loads(line).get("query"))
            except Exception:
                continue
            if not q:
                continue
            h = shannon_entropy(q)
            ent_bins[round(h / BIN)] += 1
            lens[len(q)] += 1
            ents.append(h)
    return ent_bins, lens, np.asarray(ents, dtype=np.float32)


def bar_line(counters, step, xlabel, title, out_png):
    """Batang saling tumpang tindih (depan-belakang) + garis; legenda hanya dari garis."""
    keys = sorted(set().union(*[c.keys() for c in counters.values()]))
    x = np.array(keys, dtype=float) * step
    fig, ax = plt.subplots(figsize=(14, 6))
    for z, (name, c) in enumerate(counters.items()):
        total = sum(c.values())
        y = np.array([c.get(k, 0) / total for k in keys])
        ax.bar(x, y, width=step, facecolor=to_rgba(COLORS[name], 0.35), edgecolor="black", linewidth=0.5, zorder=2 + z)
        ax.plot(x, y, color=COLORS[name], lw=1.8, marker="o", ms=2.5, label=name, zorder=10 + z)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Frequency")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / out_png, dpi=150)
    plt.close(fig)


def main():
    ent_c, len_c, stats = {}, {}, {}
    for name, path in DATASETS.items():
        print(f"scanning {path} ...", file=sys.stderr, flush=True)
        e, l, arr = scan(path)
        ent_c[name], len_c[name] = e, l
        lens_arr = np.repeat(list(l.keys()), list(l.values()))
        stats[name] = {
            "n": int(arr.size),
            "entropy_mean": float(arr.mean()), "entropy_std": float(arr.std()),
            "entropy_median": float(np.median(arr)),
            "entropy_p5": float(np.percentile(arr, 5)), "entropy_p95": float(np.percentile(arr, 95)),
            "length_mean": float(lens_arr.mean()), "length_median": float(np.median(lens_arr)),
            "length_p95": float(np.percentile(lens_arr, 95)),
        }
        np.save(OUT / f"entropy_{name}.npy", arr)

    bar_line(ent_c, BIN, "Shannon entropy query",
             "Distribtion of Requests", "entropy_distribution.png")
    # panjang: batasi ke p99.5 gabungan agar terbaca
    all_len = Counter()
    for c in len_c.values():
        all_len.update(c)
    lim = np.percentile(np.repeat(list(all_len.keys()), list(all_len.values())), 99.5)
    clipped = {k: Counter({x: v for x, v in c.items() if x <= lim}) for k, c in len_c.items()}
    bar_line(clipped, 1.0, f"Panjang query (karakter, ≤ p99.5 = {int(lim)})",
             "Distribusi panjang query DNS", "length_distribution.png")

    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
