from __future__ import annotations
import numpy as np
from .config import Cfg

class CatBoostModel:
    def __init__(self, cfg: Cfg, params, k, seed):
        self.p = dict(cfg.cb_params)
        self.p.update(params or {})
        self.p.update(classes_count=k, random_seed=seed)
        self.k = k
        self.chunk = cfg.predict_chunk
    def fit(self, X, y, w, Xe, ye, we):
        from catboost import CatBoostClassifier, Pool
        self.m = CatBoostClassifier(**self.p)
        self.m.fit(Pool(X, y, weight=w), eval_set=Pool(Xe, ye, weight=we))
        self.n_iter = int(self.m.tree_count_)
        return self
    def predict_proba(self, X):
        out = np.empty((len(X), self.k), np.float32)
        for i in range(0, len(X), self.chunk):
            out[i:i + self.chunk] = self.m.predict_proba(X[i:i + self.chunk])
        return out
    @staticmethod
    def suggest(trial):
        return dict(
            depth=trial.suggest_int("depth", 4, 8),
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 100.0, log=True),
            min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 20, 5000, log=True),
            random_strength=trial.suggest_float("random_strength", 0.5, 12.0),
            subsample=trial.suggest_float("subsample", 0.5, 0.95))

BACKENDS = {"catboost": CatBoostModel}

def make(cfg: Cfg, params, k, seed):
    return BACKENDS[cfg.backend](cfg, params, k, seed)

def suggest(cfg: Cfg, trial):
    return BACKENDS[cfg.backend].suggest(trial)