from __future__ import annotations
from dataclasses import dataclass, field
from typing import List
import numpy as np
from scipy.stats import rankdata
from .config import Cfg
EPS = 1e-12
STAT_PREFIX = ("MEAN_", "SD_", "SKEW_", "KURT_", "MIN_", "MAX_", "MED_",
               "P25_", "P75_")
SPEC_SUFFIX = ("_energy", "_entropy", "_centroid", "_bandwidth", "_rolloff",
               "_peak_ratio", "_max_freq", "_lowhigh")

def block_of(col):
    for p in STAT_PREFIX:
        if col.startswith(p):
            return col[len(p):]
    for s in SPEC_SUFFIX:
        if col.endswith(s):
            return col[:-len(s)]
    return col.split("__")[0]

def sample_rows(rows, n, seed):
    """Select random sample of rows"""
    rows = np.asarray(rows)
    if len(rows) <= n:
        return rows
    return np.sort(np.random.default_rng(seed).choice(rows, n, replace=False))

def n_unique(V):
    finite = np.isfinite(V)
    S = np.sort(np.where(finite, V, np.inf), axis=0)
    with np.errstate(invalid="ignore"):
        step = (np.diff(S, axis=0) > 0) & np.isfinite(S[1:])
    return step.sum(0) + finite.any(0)

def label_free_filter(V, cfg: Cfg):
    """Remove features with many NaNs, close to 0 variance"""
    finite = np.isfinite(V)
    nan_ok = (1.0 - finite.mean(0)) <= cfg.sel_max_nan
    with np.errstate(all="ignore"):
        var_ok = np.nan_to_num(np.nanvar(np.where(finite, V, np.nan), 0), nan=0.0) > cfg.sel_min_var
    return nan_ok & var_ok & (n_unique(V) >= cfg.sel_min_unique)

def ranks(V):
    R = np.full(V.shape, 0.5)
    for j in range(V.shape[1]):
        ok = np.isfinite(V[:, j])
        if ok.sum() > 1:
            R[ok, j] = (rankdata(V[ok, j]) - 1) / (ok.sum() - 1)
    return R

def class_scores(R, y, w, k):
    """Scores features per class, 1 vs all and F statistic"""
    W = w.sum()
    gm = (w[:, None] * R).sum(0) / W
    gv = (w[:, None] * (R - gm) ** 2).sum(0) / W
    d = np.zeros((k, R.shape[1]))
    ssb = np.zeros(R.shape[1])
    for c in range(k):
        m = y == c
        wc = w[m].sum()
        if wc <= 0 or wc >= W or m.sum() < 2:
            continue
        mc = (w[m, None] * R[m]).sum(0) / wc
        vc = (w[m, None] * (R[m] - mc) ** 2).sum(0) / wc
        mr = (gm * W - mc * wc) / (W - wc)
        vr = np.clip((gv + gm ** 2) * W / (W - wc)
                     - (vc + mc ** 2) * wc / (W - wc) - mr ** 2, EPS, None)
        pooled = np.sqrt(np.clip((wc * vc + (W - wc) * vr) / W, EPS, None))
        d[c] = np.abs(mc - mr) / pooled
        ssb += wc * (mc - gm) ** 2
    return d, ssb / np.clip(W * gv - ssb, EPS, None)

def candidate_order(d, fstat, per_class):
    order, seen = [], set()
    per = [np.argsort(-d[c]) for c in range(d.shape[0]) if d[c].any()]
    for i in range(per_class):
        for p in per:
            j = int(p[i]) if i < len(p) else None
            if j is not None and j not in seen:
                seen.add(j)
                order.append(j)
    for j in np.argsort(-fstat):
        if int(j) not in seen:
            seen.add(int(j))
            order.append(int(j))
    return order

def qbin(r, nbins):
    """MI rank bins"""
    return np.minimum((r * nbins).astype(int), nbins - 1)

def mi_norm(a, b, nbins):
    """Calculate normalized mutual inforamtion between two features that are binned"""
    j = np.bincount(a * nbins + b, minlength=nbins * nbins).reshape(nbins, nbins)
    j = j / j.sum()
    px, py = j.sum(1), j.sum(0)
    nz = j > 0
    mi = float((j[nz] * np.log(j[nz] / np.outer(px, py)[nz])).sum())
    h = min(-(px[px > 0] * np.log(px[px > 0])).sum(),
            -(py[py > 0] * np.log(py[py > 0])).sum())
    return mi / h if h > EPS else 0.0

def prune(R, order, cols, cfg: Cfg):
    """Remove features that are redundant"""
    n_max = cfg.sel_max_features
    if cfg.sel_redundancy == "none":
        return order[:n_max]
    Z = ((R - R.mean(0)) / np.clip(R.std(0), EPS, None)).astype(np.float32)
    B = qbin(R, cfg.sel_nbins) if cfg.sel_redundancy == "mi" else None
    kept, by_block = [], {}
    Zk = np.empty((len(R), n_max), np.float32)
    for j in order:
        if len(kept) >= n_max:
            break
        m = len(kept)
        if m and np.max(np.abs(Zk[:, :m].T @ Z[:, j]) / len(R)) >= cfg.sel_r_thresh:
            continue
        blk = block_of(cols[j])
        if B is not None and any(mi_norm(B[:, j], B[:, i], cfg.sel_nbins)
                                 >= cfg.sel_mi_thresh
                                 for i in by_block.get(blk, ())):
            continue
        Zk[:, m] = Z[:, j]
        kept.append(j)
        by_block.setdefault(blk, []).append(j)
    return kept

@dataclass
class FeatureSelector:
    cols: List[str] = field(default_factory=list)
    n_in: int = 0
    n_filtered: int = 0
    def fit(self, X, rows, y, w, cols, k, cfg: Cfg, seed):
        rows = sample_rows(rows, cfg.sel_sample_rows, seed)
        V = np.asarray(X[rows], np.float64)
        ok = np.flatnonzero(label_free_filter(V, cfg))
        R = ranks(V[:, ok])
        d, fstat = class_scores(R, y[rows], w[rows].astype(np.float64), k)
        order = candidate_order(d, fstat, cfg.sel_per_class)
        keep = prune(R, order, [cols[i] for i in ok], cfg)
        self.cols = [cols[ok[i]] for i in keep]
        self.n_in, self.n_filtered = len(cols), len(ok)
        return self
    def index(self, cols):
        pos = {c: i for i, c in enumerate(cols)}
        return np.array([pos[c] for c in self.cols], np.int64)