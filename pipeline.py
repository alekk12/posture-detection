from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional
import numpy as np
import pandas as pd
from . import data, decode, fuse, models, splits
from .config import NULL, Cfg
from .select import FeatureSelector
from .weights import floor_array, purity, sample_weights

class LeakError(RuntimeError):
    pass

@dataclass
class Setting:
    floors: Dict[str, float]
    floor_default: float
    alpha: float
    params: Dict
    @classmethod
    def initial(cls, cfg: Cfg):
        return cls(dict(cfg.floors), cfg.floor_default, cfg.class_alpha, dict(cfg.params))

class Index:
    def __init__(self, tabs, frames, log=print):
        self.tabs = tabs
        self.frames = frames
        self.recs = {s: t.meta.groupby("rec", sort=False).indices for s, t in tabs.items()}
        every = set().union(*(set(r) for r in self.recs.values()))
        self.common = set.intersection(*(set(r) for r in self.recs.values())) & set(frames)
        if every - self.common:
            log(f"[index] skipping {len(every - self.common)} recordings missing a scale "
                f"or frame labels: {sorted(every - self.common)[:5]}")
        metas = pd.concat([t.meta[["rec", "baby", "task"]] for t in tabs.values()])
        self.baby_of = dict(zip(metas["rec"], metas["baby"]))
        self.task_of = dict(zip(metas["rec"], metas["task"]))
    def recordings(self, babies, tasks=None):
        b = set(babies)
        return sorted(r for r in self.common if self.baby_of[r] in b
                      and (not tasks or self.task_of[r] in set(tasks)))

def training_rows(meta, babies, cfg: Cfg, scale):
    m = meta["baby"].isin(set(babies)).to_numpy()
    if cfg.train_tasks:
        m = m & meta["task"].isin(set(cfg.train_tasks)).to_numpy()
    return m & data.decimate(meta, cfg.train_decim.get(scale, 1))

def es_split(rows, baby, frac, seed):
    ub = np.array(sorted(set(baby[rows])))
    if len(ub) < 2:
        raise ValueError("early stopping needs at least two training infants")
    rng = np.random.default_rng(seed)
    n = min(len(ub) - 1, max(1, int(round(frac * len(ub)))))
    held = set(rng.choice(ub, n, replace=False))
    e = np.array([b in held for b in baby[rows]])
    return rows[~e], rows[e]

@dataclass
class ScaleModel:
    scale: str
    babies: FrozenSet[str]
    selector: FeatureSelector
    model: object
    n_iter: int
    @classmethod
    def fit(cls, tab, scale, babies, classes, cfg: Cfg, setting: Setting, seed,
            selector: Optional[FeatureSelector] = None, row_frac=1.0):
        y, w, rows = training_set(tab, scale, babies, classes, cfg, setting, seed, row_frac)
        if selector is None:
            selector = fit_selector(tab, scale, babies, classes, cfg, seed)
        sel = selector.index(tab.cols)
        tr, es = es_split(rows, tab.meta["baby"].to_numpy(), cfg.es_frac, seed)
        m = models.make(cfg, setting.params, len(classes), seed)
        m.fit(_cols(tab.X, tr, sel), y[tr], w[tr], _cols(tab.X, es, sel), y[es], w[es])
        return cls(scale, frozenset(babies), selector, m, m.n_iter)
    def predict(self, tab, rows):
        return self.model.predict_proba(_cols(tab.X, rows, self.selector.index(tab.cols)))

def _cols(X, rows, sel):
    return np.ascontiguousarray(np.asarray(X[rows])[:, sel], np.float32)

def training_set(tab, scale, babies, classes, cfg: Cfg, setting: Setting, seed,
                 row_frac=1.0):
    k = len(classes)
    meta = tab.meta
    y = meta["y"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    ratio = meta["ratio"].to_numpy()
    floors = floor_array(classes, setting.floors, setting.floor_default)
    _, ok = purity(ratio, y, floors, cfg.min_weight)
    rows = np.flatnonzero(training_rows(meta, babies, cfg, scale) & ok)
    rows = data.cap_per_class(rows, y, cfg.train_cap, seed)
    if row_frac < 1.0:
        n = min(len(rows), max(k, int(row_frac * len(rows))))
        rows = np.sort(np.random.default_rng(seed).choice(rows, n, replace=False))
    w = sample_weights(y, ratio, floors, k, cfg.min_weight, setting.alpha, rows)
    return y, w, rows

def fit_selector(tab, scale, babies, classes, cfg: Cfg, seed):
    y, w, rows = training_set(tab, scale, babies, classes, cfg, Setting.initial(cfg), seed)
    return FeatureSelector().fit(tab.X, rows, y, w, tab.cols, len(classes), cfg, seed)

def scale_grids(idx: Index, scale_models, rec, cfg: Cfg):
    grid = rec_grid(idx, rec, cfg)
    G = []
    for s, sm in scale_models.items():
        rows = idx.recs[s][rec]
        m = idx.tabs[s].meta.iloc[rows]
        P = sm.predict(idx.tabs[s], rows)
        G.append(fuse.to_grid(m["start"].to_numpy(), m["end"].to_numpy(), P, grid, cfg.kernel))
    return grid, np.stack(G)

def rec_span(idx: Index, rec, cfg: Cfg):
    return data.in_span(idx.frames[rec], idx.tabs[cfg.ref_scale].meta.iloc[idx.recs[cfg.ref_scale][rec]])

def rec_grid(idx: Index, rec, cfg: Cfg):
    return idx.frames[rec].times[rec_span(idx, rec, cfg)]

def rec_labels(idx: Index, rec, classes, cfg: Cfg):
    return data.frame_codes(idx.frames[rec], classes)[rec_span(idx, rec, cfg)]

@dataclass
class Pipeline:
    classes: List[str]
    babies: FrozenSet[str]
    setting: Dict[str, Setting]
    scales: Dict[str, ScaleModel]
    fusion: fuse.Fusion
    decoder: decode.Decoder
    notes: Dict = field(default_factory=dict)
    def guard(self, baby):
        if baby in self.babies:
            raise LeakError(f"infant {baby} was used to fit this pipeline")
    def fused(self, idx: Index, rec, cfg: Cfg):
        self.guard(idx.baby_of[rec])
        grid, G = scale_grids(idx, self.scales, rec, cfg)
        return grid, self.fusion(G)

def fit_scale_models(idx, babies, classes, cfg, setting, seed, selectors=None):
    return {s: ScaleModel.fit(idx.tabs[s], s, babies, classes, cfg, setting[s], seed,
                              (selectors or {}).get(s))
            for s in cfg.scale_names()}

def fit_fusion(idx, babies, classes, cfg, setting, seed):
    init = fuse.Fusion.initial(len(classes), cfg.scale_names(), cfg.fuse_weights)
    if cfg.fusion == "fixed":
        return init, {}
    ref = idx.tabs[cfg.ref_scale].meta
    inner = splits.inner_folds(babies, ref, classes, cfg, seed)
    grids, labels = {}, {}
    for j in sorted(set(inner.values())):
        held = [b for b, f in inner.items() if f == j]
        fit_b = [b for b in babies if b not in set(held)]
        sm = fit_scale_models(idx, fit_b, classes, cfg, setting, seed + 1 + j)
        for r in idx.recordings(held, cfg.train_tasks):
            _, G = scale_grids(idx, sm, r, cfg)
            grids[r], labels[r] = G, rec_labels(idx, r, classes, cfg)
    L, y = fuse.stack_for_fit(grids, labels, cfg.fuse_max_frames, seed)
    return init.fit(L, y, cfg.w_l2, cfg.class_alpha), dict(inner_folds=inner)

def fit_decoder(idx, babies, classes, cfg):
    seqs = []
    if cfg.decoder == "learned":
        for r in idx.recordings(babies, cfg.train_tasks):
            seqs.append(rec_labels(idx, r, classes, cfg))
    return decode.Decoder.build(cfg, len(classes), classes.index(NULL), seqs)

def fit_pipeline(idx: Index, babies, classes, cfg: Cfg, seed) -> Pipeline:
    babies = sorted(set(babies))
    setting = {s: Setting.initial(cfg) for s in cfg.scale_names()}
    notes = {}
    if cfg.tune:
        from .tune import tune_settings
        setting, notes["tune"] = tune_settings(idx, babies, classes, cfg, seed)
    scales = fit_scale_models(idx, babies, classes, cfg, setting, seed)
    fusion, notes["fusion"] = fit_fusion(idx, babies, classes, cfg, setting, seed)
    decoder = fit_decoder(idx, babies, classes, cfg)
    notes["n_iter"] = {s: m.n_iter for s, m in scales.items()}
    notes["n_features"] = {s: len(m.selector.cols) for s, m in scales.items()}
    return Pipeline(classes, frozenset(babies), setting, scales, fusion, decoder, notes)

@dataclass
class Ensemble:
    members: List[Pipeline]
    decoder: decode.Decoder
    @property
    def babies(self):
        return frozenset().union(*(p.babies for p in self.members))
    def fused(self, idx, rec, cfg):
        if idx.baby_of[rec] in self.babies:
            raise LeakError(f"infant {idx.baby_of[rec]} was used to fit this ensemble")
        out = [p.fused(idx, rec, cfg) for p in self.members]
        return out[0][0], np.mean([P for _, P in out], axis=0)

@dataclass
class Router:
    folds: Dict[str, int]
    pipelines: Dict[int, Pipeline]
    ensemble: Ensemble
    def can_predict(self, baby):
        return baby in self.folds or baby not in self.ensemble.babies
    def route(self, baby):
        f = self.folds.get(baby)
        if f is None:
            return self.ensemble, self.ensemble.decoder
        p = self.pipelines[f]
        return p, p.decoder
    def predict(self, idx, rec, cfg):
        model, dec = self.route(idx.baby_of[rec])
        grid, P = model.fused(idx, rec, cfg)
        return grid, P, dec(P)

def fit_router(idx, split, classes, cfg: Cfg, log=print):
    pipes = {}
    for k in sorted(set(split["folds"].values())):
        train_b = [b for b, f in split["folds"].items() if f != k]
        log(f"[fold {k}] fitting on {len(train_b)} infants")
        pipes[k] = fit_pipeline(idx, train_b, classes, cfg, cfg.seed + 100 * k)
        log(f"[fold {k}] trees {pipes[k].notes['n_iter']} "
            f"features {pipes[k].notes['n_features']}")
    ens = Ensemble(list(pipes.values()), fit_decoder(idx, split["dev"], classes, cfg))
    return Router(dict(split["folds"]), pipes, ens)

def fit_quick(idx, split, classes, cfg: Cfg, log=print):
    log(f"[quick] fitting one pipeline on {len(split['dev'])} dev infants")
    pipe = fit_pipeline(idx, split["dev"], classes, cfg, cfg.seed)
    log(f"[quick] trees {pipe.notes['n_iter']} features {pipe.notes['n_features']}")
    return Router({}, {}, Ensemble([pipe], pipe.decoder))