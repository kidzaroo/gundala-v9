"""GPU MLP classifier (PyTorch) with the same hyperparameters as ``sklearn.neural_network.MLPClassifier``.

Used for ``mlp`` only when ``runtime.device: cuda``. It mirrors sklearn's training loop:
Adam (beta1=0.9, beta2=0.999, eps=1e-8), log-loss, L2 penalty ``0.5 * alpha * sum(W**2) / batch``
on weights (not biases), reshuffling every epoch, and the same stopping rule
(``n_iter_no_change`` epochs without improving the training loss -- or, with
``early_stopping``, the validation accuracy -- by more than ``tol``; the best weights are
restored in the latter case). Weight initialisation and float32 arithmetic differ from
sklearn, so numbers are close but not bit-identical.

The training matrix is copied to the GPU once; batches are index slices on the device.
The fitted module is kept on the CPU so the saved pipeline can be loaded without a GPU.
"""

from __future__ import annotations

import copy

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise ImportError("runtime.device=cuda needs PyTorch for mlp: pip install torch") from exc
    return torch


class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, hidden_layer_sizes=(128, 64), activation="relu", alpha=0.0001, batch_size=256,
                 learning_rate_init=0.001, max_iter=200, tol=1e-4, early_stopping=False,
                 validation_fraction=0.1, n_iter_no_change=10, random_state=None, device="cuda"):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.alpha = alpha
        self.batch_size = batch_size
        self.learning_rate_init = learning_rate_init
        self.max_iter = max_iter
        self.tol = tol
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.random_state = random_state
        self.device = device

    def _build(self, n_in: int):
        torch = _torch()
        acts = {"relu": torch.nn.ReLU, "tanh": torch.nn.Tanh, "logistic": torch.nn.Sigmoid,
                "identity": torch.nn.Identity}
        if self.activation not in acts:
            raise ValueError(f"Unsupported activation {self.activation!r}")
        layers, prev = [], n_in
        for h in tuple(self.hidden_layer_sizes):
            layers += [torch.nn.Linear(prev, int(h)), acts[self.activation]()]
            prev = int(h)
        layers.append(torch.nn.Linear(prev, 1))
        return torch.nn.Sequential(*layers)

    def fit(self, X, y):
        torch = _torch()
        X = np.asarray(X, dtype=np.float32)
        self.classes_, y_idx = np.unique(np.asarray(y), return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError("TorchMLPClassifier supports binary targets only.")
        self.n_features_in_ = X.shape[1]
        seed = 0 if self.random_state is None else int(self.random_state)
        torch.manual_seed(seed)
        dev = torch.device(self.device)

        X_val = y_val = None
        if self.early_stopping:
            X, X_val, y_idx, y_val = train_test_split(
                X, y_idx, test_size=self.validation_fraction, random_state=seed, stratify=y_idx)
            X_val = torch.from_numpy(X_val).to(dev)
            y_val = torch.from_numpy(y_val.astype(np.float32)).to(dev)
        Xt = torch.from_numpy(X).to(dev)
        yt = torch.from_numpy(y_idx.astype(np.float32)).to(dev)
        n = Xt.shape[0]
        bs = min(int(self.batch_size), n)

        model = self._build(X.shape[1]).to(dev)
        weights = [m.weight for m in model if isinstance(m, torch.nn.Linear)]
        opt = torch.optim.Adam(model.parameters(), lr=self.learning_rate_init, betas=(0.9, 0.999), eps=1e-8)
        bce = torch.nn.BCEWithLogitsLoss()
        gen = torch.Generator(device=dev).manual_seed(seed)

        best, best_state, no_improve = np.inf, None, 0
        self.loss_curve_ = []
        for _ in range(int(self.max_iter)):
            model.train()
            perm = torch.randperm(n, device=dev, generator=gen)
            total = torch.zeros((), device=dev)
            for start in range(0, n, bs):
                idx = perm[start:start + bs]
                loss = bce(model(Xt[idx]).squeeze(1), yt[idx])
                loss = loss + 0.5 * self.alpha * sum((w * w).sum() for w in weights) / idx.numel()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total += loss.detach() * idx.numel()
            epoch_loss = float(total) / n
            self.loss_curve_.append(epoch_loss)

            if self.early_stopping:
                model.eval()
                with torch.no_grad():
                    score = -float(((model(X_val).squeeze(1) > 0).float() == y_val).float().mean())
            else:
                score = epoch_loss
            if score > best - self.tol:
                no_improve += 1
            else:
                no_improve = 0
            if score < best:
                best = score
                if self.early_stopping:
                    best_state = copy.deepcopy(model.state_dict())
            if no_improve > self.n_iter_no_change:
                break
        self.n_iter_ = len(self.loss_curve_)
        if best_state is not None:
            model.load_state_dict(best_state)
        self.model_ = model.cpu().eval()
        return self

    def predict_proba(self, X):
        torch = _torch()
        dev = torch.device(self.device if torch.cuda.is_available() else "cpu")
        model = self.model_.to(dev)
        X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        out = []
        with torch.no_grad():
            for start in range(0, X.shape[0], 1 << 20):
                out.append(torch.sigmoid(model(X[start:start + (1 << 20)].to(dev)).squeeze(1)).cpu())
        self.model_ = model.cpu()
        p = torch.cat(out).numpy().astype(np.float64)
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]
