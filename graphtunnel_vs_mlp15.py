"""MLP with the 15 s window vs GraphTunnel as published, on the same events and the same SLD split.

GraphTunnel (Gao et al., IEEE TIFS 2024, doi 10.1109/TIFS.2024.3443596), Section III-B/C:

* One recursive resolution path per DNS query: the queried FQDN, then every parent zone up to the root
  (``a.b.example.com`` -> ``b.example.com`` -> ``example.com`` -> ``com`` -> ``.``). Zeek logs of the
  client side do not show the resolver's hops, so the zone hierarchy of the name stands for them.
  A node is a unique domain of the graph: paths that share a zone share its node.
* K = 20 paths form one graph, joined by a central gateway node (zero features) linked to each queried
  FQDN. Gateway = ``(src_ip, SLD)``; its events, in ``(timestamp, event_id)`` order, are cut into
  consecutive non-overlapping graphs of K paths (the last one of a gateway may be smaller).
* Node features F1-F7: F2-F5 from the node's own name (part below the SLD); F1 record-type score,
  F6 first TTL and F7 IP length are the mean over the queries whose path passes the node.
  Edge feature F8 = rtt / Ln, Ln = number of layers of the path; mean over the paths using the edge.
* Features are log1p-transformed and standardised with TRAIN statistics (the paper gives no scaling).
* GraphSAGE (mean aggregation, edge features concatenated to the messages), ``SAGE_LAYERS`` layers; the
  embedding of the central node goes through a linear layer to two classes; argmax decides.
  Batch 64 graphs, learning rate 0.005 (paper), Adam, ``EPOCHS`` epochs. Pure PyTorch, no PyG needed.

MLP 15 s: the v2 pipeline (``query_only`` per-query + 15 s window features, project MLP defaults, v2
validation threshold) from ``tunnel_vs_hardneg_v2.py`` via ``tunnel_vs_hardneg_v3.py``.

Both are trained on tunnel vs (benign + hard negative) of TRAIN and scored per event on TEST: every
event takes the decision of the graph it belongs to. The split is ``tvh.split_by_sld`` (seed 42) on the
features of experiment 20, so a gateway (one SLD) is never on both sides.

    python graphtunnel_vs_mlp15.py prepare               # raw captures -> graphs.npz + graph_events.parquet
    python graphtunnel_vs_mlp15.py run --device cuda     # train both, metrics.csv, models/

``run`` reads ``features.parquet`` and ``prepare_counts.json`` of experiment 20 (``--features-dir``),
written by ``tunnel_vs_hardneg_v3.py prepare``. Saved models: ``models/mlp15.joblib`` (+ ``mlp15.json``
with threshold and columns) and ``models/graphtunnel.pt`` (weights, feature scaling, settings); use
:class:`GraphTunnelDetector` to run the latter on a stream of Zeek DNS records.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import tunnel_vs_hardneg_v3 as v3
from src.domain_utils import get_registrable_domain, normalize_query
from src.split import deduplicate

tvh = v3.tvh
logger = logging.getLogger("graphtunnel_vs_mlp15")

K_PATHS = 20
SAGE_LAYERS = 3       # the paper leaves the depth n open; 3 reaches the SLD node from the gateway
HIDDEN = 64
BATCH_GRAPHS = 64     # paper
LEARNING_RATE = 0.005  # paper
EPOCHS = 20
EVAL_KINDS = ("tunnel", "benign", "hard_negative")
GATEWAY = "<gateway>"


# ----------------------------------------------------------------------------- graphs
def domain_chain(query: str) -> list[str]:
    """Queried name, then every parent zone, then the root."""
    chain, name = [], query.strip(".")
    while name:
        chain.append(name)
        name = name.split(".", 1)[1] if "." in name else ""
    return chain + ["."]


def build_graph(paths: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(x [n, 7], edge_index [2, 2e], edge_attr [2e, 1])`` of one graph; node 0 is the gateway.

    ``paths``: dicts with ``query``, ``sld``, ``f1``, ``ttl``, ``size``, ``rtt``.
    """
    index = {GATEWAY: 0}
    lexical = [np.zeros(4)]
    query_sums, query_counts = [np.zeros(3)], [0]
    edges = defaultdict(lambda: [0.0, 0])
    for path in paths:
        chain = domain_chain(path["query"])
        f8 = path["rtt"] / max(len(chain) - 1, 1)
        attributes = np.array([path["f1"], path["ttl"], path["size"]])
        previous = 0
        for name in chain:
            node = index.get(name)
            if node is None:
                node = index[name] = len(index)
                sld = path["sld"]
                sub = name[: -len(sld) - 1] if sld and name.endswith("." + sld) else ""
                lexical.append(np.array(v3.subdomain_features(sub)))
                query_sums.append(np.zeros(3))
                query_counts.append(0)
            query_sums[node] = query_sums[node] + attributes
            query_counts[node] += 1
            edge = edges[(previous, node) if previous < node else (node, previous)]
            edge[0] += f8
            edge[1] += 1
            previous = node
    means = np.array(query_sums) / np.maximum(np.array(query_counts), 1)[:, None]
    lexical = np.array(lexical)
    x = np.column_stack([means[:, 0], lexical, means[:, 1], means[:, 2]])  # F1, F2-F5, F6, F7
    pairs = np.array(list(edges.keys()), dtype=np.int64).reshape(-1, 2)
    weights = np.array([total / count for total, count in edges.values()])
    edge_index = np.concatenate([pairs, pairs[:, ::-1]]).T  # undirected
    edge_attr = np.concatenate([weights, weights])[:, None]
    return x, edge_index, edge_attr


def path_attributes(events: pd.DataFrame) -> pd.DataFrame:
    """Per-event inputs of a path (missing TTL, size and rtt are 0, as in graphtunnel-repro)."""
    return pd.DataFrame({
        "query": events["query"].fillna("").astype(str),
        "sld": events["sld"].fillna("").astype(str),
        "f1": events["qtype_name"].map(lambda q: v3.RECORD_TYPE_SCORE.get(str(q), 0.0)),
        "ttl": events["ttls"].map(lambda v: float(v[0]) if isinstance(v, (list, tuple, np.ndarray)) and len(v) else 0.0),
        "size": pd.to_numeric(events["size_bytes"], errors="coerce").fillna(0.0),
        "rtt": pd.to_numeric(events["rtt"], errors="coerce").fillna(0.0).clip(lower=0.0),
    }, index=events.index)


def build_all_graphs(events: pd.DataFrame) -> tuple[dict, np.ndarray]:
    """Graphs of every gateway; returns the packed arrays and the graph id of every event."""
    order = np.lexsort((events["event_id"].to_numpy(str), events["timestamp"].to_numpy(float),
                        events["sld"].to_numpy(str), events["src_ip"].to_numpy(str)))
    keys = (events["src_ip"] + "|" + events["sld"]).to_numpy()[order]
    paths = path_attributes(events).to_dict("records")
    graph_of_event = np.empty(len(events), dtype=np.int64)
    xs, edge_indices, edge_attrs = [], [], []
    start = 0
    while start < len(order):
        end = start
        while end < len(order) and end - start < K_PATHS and keys[end] == keys[start]:
            end += 1
        rows = order[start:end]
        x, edge_index, edge_attr = build_graph([paths[i] for i in rows])
        graph_of_event[rows] = len(xs)
        xs.append(x)
        edge_indices.append(edge_index)
        edge_attrs.append(edge_attr)
        start = end
    packed = {
        "x": np.concatenate(xs).astype(np.float32),
        "edge_index": np.concatenate(edge_indices, axis=1).astype(np.int64),
        "edge_attr": np.concatenate(edge_attrs).astype(np.float32),
        "node_ptr": np.r_[0, np.cumsum([len(x) for x in xs])],
        "edge_ptr": np.r_[0, np.cumsum([e.shape[1] for e in edge_indices])],
    }
    return packed, graph_of_event


# ----------------------------------------------------------------------------- prepare
def prepare(args) -> None:
    """The events of ``tunnel_vs_hardneg_v3.prepare`` (same keep rule, dedupe and kinds), context rows kept."""
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    counts = json.loads((Path(args.features_dir) / "prepare_counts.json").read_text())

    hard = v3.read_events(args.hard_negative, "hard_negative")
    hard_keys = set(zip(hard["uid"], hard["timestamp"]))
    hard_slds = set(hard["query"].map(get_registrable_domain))
    del hard

    def keep_benign(record: dict) -> bool:
        sld = get_registrable_domain(normalize_query(record.get("query")))
        group = f"{record.get('id.orig_h')}|{sld}".encode()
        return sld in hard_slds or zlib.crc32(group) % 100 < tvh.BENIGN_GROUP_PERCENT

    benign, report = deduplicate(v3.read_events(args.benign, "benign", keep_benign))
    logger.info("benign dedupe: %s", report)
    benign["sld"] = benign["query"].map(lambda q: get_registrable_domain(normalize_query(q)))
    is_hard = pd.Series(list(zip(benign["uid"], benign["timestamp"])), index=benign.index).isin(hard_keys)
    group = (benign["src_ip"] + "|" + benign["sld"]).map(lambda g: zlib.crc32(g.encode()) % 100)
    benign["kind"] = np.where(is_hard, "hard_negative",
                              np.where(group < tvh.BENIGN_GROUP_PERCENT, "benign", "context"))

    tunnel = v3.read_events(args.tunnel, "tunnel")
    tunnel["sld"] = tunnel["query"].map(lambda q: get_registrable_domain(normalize_query(q)))
    tunnel, report = deduplicate(tunnel[tunnel["sld"].isin(counts["tunnel_slds"])].reset_index(drop=True))
    logger.info("tunnel dedupe: %s", report)
    tunnel = tunnel.assign(kind="tunnel", label=1)

    events = pd.concat([benign, tunnel], ignore_index=True)
    events["query"] = events["query"].map(normalize_query)
    packed, graph_of_event = build_all_graphs(events)
    columns = ["event_id", "kind", "label", "timestamp", "src_ip", "sld"]
    events[columns].assign(graph=graph_of_event).to_parquet(out / "graph_events.parquet", index=False)
    np.savez_compressed(out / "graphs.npz", **packed)
    logger.info("graphs: %d graphs, %d nodes, %d events %s", len(packed["node_ptr"]) - 1, len(packed["x"]),
                len(events), events["kind"].value_counts().to_dict())


# ----------------------------------------------------------------------------- GraphSAGE
def make_model(n_node: int = 7, n_edge: int = 1, hidden: int = HIDDEN, layers: int = SAGE_LAYERS):
    import torch
    from torch import nn

    class SAGELayer(nn.Module):
        """h_i' = W_self h_i + W_neigh mean_j [h_j || e_ij]."""

        def __init__(self, d_in: int, d_out: int):
            super().__init__()
            self.self_lin = nn.Linear(d_in, d_out)
            self.neigh_lin = nn.Linear(d_in + n_edge, d_out)

        def forward(self, h, src, dst, edge_attr):
            messages = torch.cat([h[src], edge_attr], dim=1)
            summed = torch.zeros(h.shape[0], messages.shape[1], device=h.device).index_add_(0, dst, messages)
            degree = torch.bincount(dst, minlength=h.shape[0]).clamp(min=1).unsqueeze(1)
            return self.self_lin(h) + self.neigh_lin(summed / degree)

    class GraphSAGE(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([SAGELayer(n_node if i == 0 else hidden, hidden) for i in range(layers)])
            self.out = nn.Linear(hidden, 2)

        def forward(self, x, edge_index, edge_attr, centers):
            h, (src, dst) = x, edge_index
            for layer in self.layers:
                h = torch.relu(layer(h, src, dst, edge_attr))
            return self.out(h[centers])

    return GraphSAGE()


def collate(graphs: dict, ids: np.ndarray, scale: dict, device):
    """One batch: node/edge slices of ``ids`` with offsets; log1p + scaled features; centre = node 0 of each graph."""
    import torch
    node_ptr, edge_ptr = graphs["node_ptr"], graphs["edge_ptr"]
    xs, edges, attrs, centers, offset = [], [], [], [], 0
    for g in ids:
        xs.append(graphs["x"][node_ptr[g]:node_ptr[g + 1]])
        edges.append(graphs["edge_index"][:, edge_ptr[g]:edge_ptr[g + 1]] + offset)
        attrs.append(graphs["edge_attr"][edge_ptr[g]:edge_ptr[g + 1]])
        centers.append(offset)
        offset += node_ptr[g + 1] - node_ptr[g]
    x = (np.log1p(np.concatenate(xs)) - scale["x_mean"]) / scale["x_std"]
    edge_attr = (np.log1p(np.concatenate(attrs)) - scale["e_mean"]) / scale["e_std"]
    as_tensor = lambda a, dtype: torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=device)
    return (as_tensor(x, torch.float32), as_tensor(np.concatenate(edges, axis=1), torch.long),
            as_tensor(edge_attr, torch.float32), as_tensor(np.array(centers), torch.long))


def fit_scale(graphs: dict, ids: np.ndarray) -> dict:
    """Mean/std of node and edge features over the training graphs (log1p first: TTL and size are heavy-tailed)."""
    nodes = np.log1p(np.concatenate([graphs["x"][graphs["node_ptr"][g]:graphs["node_ptr"][g + 1]] for g in ids]))
    edges = np.log1p(np.concatenate([graphs["edge_attr"][graphs["edge_ptr"][g]:graphs["edge_ptr"][g + 1]] for g in ids]))
    std = lambda a: np.where(a.std(0) > 0, a.std(0), 1.0)
    return {"x_mean": nodes.mean(0), "x_std": std(nodes), "e_mean": edges.mean(0), "e_std": std(edges)}


def predict_graphs(model, graphs: dict, ids: np.ndarray, scale: dict, device, batch: int = 1024) -> np.ndarray:
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(ids), batch):
            logits = model(*collate(graphs, ids[start:start + batch], scale, device))
            out.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.empty(0)


def train_graphtunnel(graphs: dict, ids: np.ndarray, labels: np.ndarray, device: str):
    import torch
    torch.manual_seed(tvh.SEED)
    rng = np.random.default_rng(tvh.SEED)
    scale = fit_scale(graphs, ids)
    model = make_model().to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = torch.nn.CrossEntropyLoss()
    for epoch in range(EPOCHS):
        model.train()
        order = rng.permutation(len(ids))
        losses = []
        for start in range(0, len(order), BATCH_GRAPHS):
            batch = order[start:start + BATCH_GRAPHS]
            optimiser.zero_grad()
            loss = loss_fn(model(*collate(graphs, ids[batch], scale, device)),
                           torch.as_tensor(labels[batch], dtype=torch.long, device=device))
            loss.backward()
            optimiser.step()
            losses.append(loss.item())
        logger.info("graphtunnel epoch %d/%d: loss=%.5f", epoch + 1, EPOCHS, float(np.mean(losses)))
    return model, scale


# ----------------------------------------------------------------------------- metrics
def event_metrics(kind: pd.Series, flag: np.ndarray) -> dict:
    """Per-event metrics; negatives are benign + hard negative."""
    kind = kind.to_numpy()
    tunnel, hard, benign = kind == "tunnel", kind == "hard_negative", kind == "benign"
    tp, fn = int((flag & tunnel).sum()), int((~flag & tunnel).sum())
    fp_hard, fp_benign = int((flag & hard).sum()), int((flag & benign).sum())
    fp = fp_hard + fp_benign
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"overall_fpr": fp / int((hard | benign).sum()), "fpr_hard_negative": fp_hard / int(hard.sum()),
            "fpr_benign": fp_benign / int(benign.sum()), "recall": recall, "precision": precision,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "tp": tp, "fn": fn, "fp_hard_negative": fp_hard, "fp_benign": fp_benign,
            "test_tunnel": int(tunnel.sum()), "test_hard_negative": int(hard.sum()), "test_benign": int(benign.sum())}


# ----------------------------------------------------------------------------- run
def run(args) -> None:
    import torch
    out = Path(args.output)
    (out / "models").mkdir(parents=True, exist_ok=True)
    v3.DEVICE = args.device
    device = torch.device(args.device)

    table = pd.read_parquet(Path(args.features_dir) / "features.parquet")
    subset = tvh.split_by_sld(table)
    sld_subset = pd.Series(subset.to_numpy(), index=table["sld"]).groupby(level=0).first()
    rows = table["kind"].isin(EVAL_KINDS).to_numpy()
    table, subset = table[rows].reset_index(drop=True), subset[rows].reset_index(drop=True)

    events = pd.read_parquet(out / "graph_events.parquet")
    events["subset"] = events["sld"].map(sld_subset)
    evaluated = events[events["kind"].isin(EVAL_KINDS)]
    missing = set(table["event_id"]) ^ set(evaluated["event_id"])
    if missing:
        raise ValueError(f"{len(missing)} events differ between graph_events.parquet and features.parquet")

    # ---- MLP 15 s
    selection = tvh.select_features(tvh.WINDOW, "query_only")
    start = time.perf_counter()
    mlp, threshold, _ = tvh.fit_and_threshold("mlp", selection, table, subset, args.n_jobs)
    mlp_seconds = time.perf_counter() - start
    joblib.dump(mlp, out / "models" / "mlp15.joblib")
    (out / "models" / "mlp15.json").write_text(json.dumps(
        {"threshold": threshold, "window_seconds": tvh.WINDOW, "columns": selection.all_columns,
         "continuous": selection.continuous, "binary": selection.binary, "categorical": selection.categorical},
        indent=2))
    test = table[subset == "test"].reset_index(drop=True)
    mlp_proba = tvh.score(mlp, test[selection.all_columns])
    mlp_row = {"model": "mlp_15s", "threshold": threshold, "fit_seconds": mlp_seconds,
               **event_metrics(test["kind"], mlp_proba >= threshold)}
    logger.info("mlp_15s: %s", mlp_row)

    # ---- GraphTunnel
    graphs = dict(np.load(out / "graphs.npz"))
    per_graph = evaluated.groupby("graph").agg(label=("label", "max"), mixed=("label", "nunique"),
                                               subset=("subset", "first"))
    logger.info("graphs with events of both labels: %d", int((per_graph["mixed"] > 1).sum()))
    train_ids = per_graph.index[per_graph["subset"] != "test"].to_numpy()
    test_ids = per_graph.index[per_graph["subset"] == "test"].to_numpy()
    start = time.perf_counter()
    model, scale = train_graphtunnel(graphs, train_ids, per_graph.loc[train_ids, "label"].to_numpy(), device)
    gt_seconds = time.perf_counter() - start
    torch.save({"state_dict": model.state_dict(), "scale": scale, "k_paths": K_PATHS, "layers": SAGE_LAYERS,
                "hidden": HIDDEN, "record_type_score": v3.RECORD_TYPE_SCORE}, out / "models" / "graphtunnel.pt")

    graph_proba = pd.Series(predict_graphs(model, graphs, test_ids, scale, device), index=test_ids)
    test_events = evaluated[evaluated["subset"] == "test"]
    proba = test_events["graph"].map(graph_proba).to_numpy()
    gt_row = {"model": "graphtunnel", "threshold": 0.5, "fit_seconds": gt_seconds,
              **event_metrics(test_events["kind"], proba > 0.5)}  # argmax of two classes
    graph_flag, graph_label = graph_proba.to_numpy() > 0.5, per_graph.loc[test_ids, "label"].to_numpy() == 1
    gt_row.update(graph_test=len(test_ids), graph_tp=int((graph_flag & graph_label).sum()),
                  graph_fp=int((graph_flag & ~graph_label).sum()), graph_fn=int((~graph_flag & graph_label).sum()))
    logger.info("graphtunnel: %s", gt_row)

    pd.DataFrame([mlp_row, gt_row]).to_csv(out / "metrics.csv", index=False)
    pd.concat([
        test[["event_id", "kind"]].assign(model="mlp_15s", proba=mlp_proba, flag=mlp_proba >= threshold),
        test_events[["event_id", "kind", "graph"]].assign(model="graphtunnel", proba=proba, flag=proba > 0.5),
    ]).to_parquet(out / "test_predictions.parquet", index=False)


# ----------------------------------------------------------------------------- real time
class GraphTunnelDetector:
    """Saved GraphTunnel on a stream of Zeek DNS records (``dns.log`` JSON, one dict per record).

    ``update(record)`` returns ``None`` until a gateway ``(src_ip, SLD)`` holds K paths, then
    ``(gateway, tunnel_probability, is_tunnel, uids)`` for that graph. ``flush()`` scores the
    unfinished graphs.
    """

    def __init__(self, path: str, device: str = "cpu"):
        import torch
        saved = torch.load(path, map_location=device, weights_only=False)
        self.model = make_model(hidden=saved["hidden"], layers=saved["layers"]).to(device)
        self.model.load_state_dict(saved["state_dict"])
        self.scale, self.k, self.device = saved["scale"], saved["k_paths"], device
        self.buffers = defaultdict(list)

    def update(self, record: dict):
        query = normalize_query(record.get("query"))
        sld = get_registrable_domain(query)
        ttls, rtt = record.get("TTLs") or [], record.get("rtt")
        gateway = (record.get("id.orig_h"), sld)
        self.buffers[gateway].append({
            "query": query, "sld": sld, "uid": record.get("uid"),
            "f1": v3.RECORD_TYPE_SCORE.get(str(record.get("qtype_name")), 0.0),
            "ttl": float(ttls[0]) if ttls else 0.0,
            "size": float(record.get("ip_len", record.get("ip_length")) or 0.0),
            "rtt": max(float(rtt), 0.0) if rtt is not None else 0.0})
        return self._score(gateway) if len(self.buffers[gateway]) >= self.k else None

    def flush(self) -> list:
        return [self._score(gateway) for gateway in list(self.buffers) if self.buffers[gateway]]

    def _score(self, gateway):
        paths = self.buffers.pop(gateway)
        x, edge_index, edge_attr = build_graph(paths)
        graphs = {"x": x.astype(np.float32), "edge_index": edge_index, "edge_attr": edge_attr.astype(np.float32),
                  "node_ptr": np.array([0, len(x)]), "edge_ptr": np.array([0, edge_index.shape[1]])}
        proba = float(predict_graphs(self.model, graphs, np.array([0]), self.scale, self.device)[0])
        return gateway, proba, proba > 0.5, [p["uid"] for p in paths]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["prepare", "run"])
    parser.add_argument("--benign", default="data/benign.json")
    parser.add_argument("--tunnel", default="data/tunnel.json")
    parser.add_argument("--hard-negative", default="data/hard_negative.json")
    parser.add_argument("--features-dir", default="outputs/experiment_20_tunnel_vs_hardneg_v3",
                        help="features.parquet + prepare_counts.json of tunnel_vs_hardneg_v3.py prepare")
    parser.add_argument("--output", default="outputs/experiment_21_graphtunnel_vs_mlp15")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    {"prepare": prepare, "run": run}[args.stage](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
