"""XGBoost classifier that trains on the GPU and predicts on the CPU.

The pipeline hands XGBoost NumPy arrays (CPU memory). Predicting with a ``cuda`` booster
on such input makes XGBoost fall back to a DMatrix copy and log
"XGBoost is running on: cuda:0, while the input data is on: cpu" for every prediction
(CV scoring, threshold validation, test). Switching the fitted booster to ``cpu`` avoids
that copy and the warning, and the saved pipeline loads on machines without a GPU.
Tree predictions are identical on both devices.
"""

from __future__ import annotations

from xgboost import XGBClassifier


class GPUTrainXGBClassifier(XGBClassifier):
    def fit(self, X, y, **kwargs):
        super().fit(X, y, **kwargs)
        self.get_booster().set_param({"device": "cpu"})
        return self
