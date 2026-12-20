"""LSTM detector and grouped filtering after Chen et al. (2021), Computers & Security 104:102095.

Paper values: subdomain part only, lowercase, separators removed, 128 characters with
post-padding (index 0), embedding -> one LSTM layer -> softmax, Adam, 20 epochs, batch size 128,
ts1=1000, ts2=5, ts3=50%. One deliberate deviation is explained in ``ChenLSTM.forward``. The paper does not state the LSTM hidden size (its "128 hidden states"
describes the sequence length), the embedding size or the learning rate; the values below are
assumptions, listed in ``DEFAULT_HIDDEN_SIZE``, ``DEFAULT_EMBEDDING_DIM`` and ``DEFAULT_LR``.

The input never contains the registrable domain, so the model cannot memorise tunnel domains.
"""

from __future__ import annotations

import copy
import logging
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve

from .domain_utils import get_subdomain

logger = logging.getLogger(__name__)

MAX_LEN = 128
PAD_INDEX = 0
OOV_INDEX = 1
DEFAULT_EMBEDDING_DIM = 64
DEFAULT_HIDDEN_SIZE = 128
DEFAULT_LR = 1e-3
PAPER_TS1 = 1000
PAPER_TS2 = 5
PAPER_TS3 = 0.5
PAPER_WHITELIST = ("baidu.com", "cloudfront.net", "gstatic.com", "rackcdn.com", "office.com")


def preprocess_fqdn(query: str) -> str:
    """Paper steps 1-3: drop the registrable domain and the separators (queries are lowercase)."""
    return get_subdomain(query).replace(".", "")


def build_vocab(strings: Iterable[str]) -> dict[str, int]:
    """Character -> index, from training strings only; other characters map to ``OOV_INDEX``."""
    chars = sorted(set().union(*map(set, strings))) if strings else []
    return {c: i + 2 for i, c in enumerate(chars)}


def encode(strings: Sequence[str], vocab: dict[str, int], max_len: int = MAX_LEN) -> np.ndarray:
    """Paper step 4: keep the first ``max_len`` characters and post-pad with ``PAD_INDEX``."""
    out = np.full((len(strings), max_len), PAD_INDEX, dtype=np.int64)
    for row, text in enumerate(strings):
        for col, char in enumerate(text[:max_len]):
            out[row, col] = vocab.get(char, OOV_INDEX)
    return out


class ChenLSTM(torch.nn.Module):
    """Embedding -> LSTM -> linear layer; softmax is applied by the loss and ``predict_proba``."""

    def __init__(self, vocab_size: int, embedding_dim: int = DEFAULT_EMBEDDING_DIM,
                 hidden_size: int = DEFAULT_HIDDEN_SIZE):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size + 2, embedding_dim, padding_idx=PAD_INDEX)
        self.lstm = torch.nn.LSTM(embedding_dim, hidden_size, batch_first=True)
        self.output = torch.nn.Linear(hidden_size, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The state at the last real character (TensorFlow's ``sequence_length``). Reading it after
        # the padded steps, as Fig. 2 of the paper draws, erases the input: validation AP stayed 0.50.
        lengths = (x != PAD_INDEX).sum(dim=1)
        steps = x[:, :max(int(lengths.max()), 1)]
        states, _ = self.lstm(self.embedding(steps))
        last = states[torch.arange(len(x), device=x.device), (lengths - 1).clamp(min=0)]
        return self.output(last * (lengths > 0).unsqueeze(1).float())


def predict_proba(model: ChenLSTM, X: np.ndarray, device: str, batch_size: int = 4096) -> np.ndarray:
    """Probability of class 1 for an encoded matrix."""
    model.to(device).eval()
    parts = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            batch = torch.from_numpy(X[start:start + batch_size]).to(device)
            parts.append(torch.softmax(model(batch), dim=1)[:, 1].cpu())
    return torch.cat(parts).numpy().astype(np.float64) if parts else np.zeros(0)


def score_strings(model: ChenLSTM, strings: Sequence[str], vocab: dict[str, int], device: str) -> np.ndarray:
    """Score each distinct string once; the model output depends only on the string."""
    unique, inverse = np.unique(np.asarray(strings, dtype=object).astype(str), return_inverse=True)
    return predict_proba(model, encode(unique.tolist(), vocab), device)[inverse]


def f1_threshold(y_true: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    """F1-maximising threshold, same rule as ``evaluation.select_threshold_on_validation``."""
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    best = int(np.argmax(f1))
    return float(thr[best]), float(f1[best])


def train_lstm(
    X: np.ndarray,
    y: np.ndarray,
    vocab_size: int,
    val_strings: Sequence[str],
    y_val: np.ndarray,
    vocab: dict[str, int],
    *,
    epochs: int = 20,
    batch_size: int = 128,
    seed: int = 42,
    device: str = "cpu",
) -> tuple[ChenLSTM, list[dict]]:
    """Train and return the epoch with the best validation F1 (lowest validation loss on ties)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ChenLSTM(vocab_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=DEFAULT_LR)
    loss_fn = torch.nn.CrossEntropyLoss()
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y.astype(np.int64))

    log: list[dict] = []
    best_key, best_state = None, None
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(Xt))
        total = 0.0
        for start in range(0, len(order), batch_size):
            index = torch.from_numpy(order[start:start + batch_size])
            logits = model(Xt[index].to(device))
            loss = loss_fn(logits, yt[index].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(index)

        proba = score_strings(model, val_strings, vocab, device)
        clipped = np.clip(proba, 1e-7, 1 - 1e-7)
        val_loss = float(-np.mean(y_val * np.log(clipped) + (1 - y_val) * np.log(1 - clipped)))
        threshold, val_f1 = f1_threshold(y_val, proba)
        log.append({"epoch": epoch, "train_loss": total / len(order), "val_loss": val_loss,
                    "val_f1": val_f1, "val_threshold": threshold})
        logger.info("epoch %d/%d train_loss=%.5f val_loss=%.5f val_f1=%.5f",
                    epoch, epochs, total / len(order), val_loss, val_f1)
        key = (val_f1, -val_loss)
        if best_key is None or key > best_key:
            best_key = key
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
    model.load_state_dict(best_state)
    return model, log


def grouped_filter(
    events: pd.DataFrame,
    flagged: np.ndarray,
    *,
    ts1: int = PAPER_TS1,
    ts2: int = PAPER_TS2,
    ts3: float = PAPER_TS3,
    whitelist: Iterable[str] = PAPER_WHITELIST,
) -> tuple[np.ndarray, np.ndarray]:
    """Algorithm 1 per UTC day: returns flags after steps 1-3 and after the whitelist (step 4).

    ``events`` needs ``timestamp``, ``sld``, ``query`` and ``src_ip``. Packets are counted as
    ``dns.log`` rows because one row holds a query and its response.
    """
    day = np.floor(events["timestamp"].to_numpy(dtype=float) / 86400).astype(np.int64)
    frame = pd.DataFrame({
        "position": np.arange(len(events)), "day": day, "sld": events["sld"].to_numpy(),
        "query": events["query"].to_numpy(), "src_ip": events["src_ip"].to_numpy(),
    })[np.asarray(flagged, dtype=bool)]

    fqdn = frame.groupby(["day", "sld", "query"], dropna=False).agg(
        packets=("position", "size"), ips=("src_ip", "nunique")).reset_index()
    fqdn = fqdn[fqdn["packets"] <= ts1]  # step 1
    group = fqdn.assign(multi=fqdn["ips"] > 1).groupby(["day", "sld"], dropna=False).agg(
        fqdns=("query", "size"), multi=("multi", "sum")).reset_index()
    group = group[(group["fqdns"] >= ts2) & (group["multi"] / group["fqdns"] <= ts3)]  # steps 2-3
    kept = fqdn.merge(group[["day", "sld"]], on=["day", "sld"])[["day", "sld", "query"]]
    survivors = frame.merge(kept, on=["day", "sld", "query"])

    after_group = np.zeros(len(events), dtype=bool)
    after_group[survivors["position"].to_numpy()] = True
    allowed = survivors.loc[~survivors["sld"].isin(set(whitelist)), "position"].to_numpy()
    after_whitelist = np.zeros(len(events), dtype=bool)
    after_whitelist[allowed] = True
    return after_group, after_whitelist
