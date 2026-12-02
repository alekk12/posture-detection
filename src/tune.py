from __future__ import annotations
import numpy as np
from sklearn.metrics import f1_score
from . import models, splits
from .config import NULL, Cfg
from .pipeline import ScaleModel, Setting, fit_selector

def suggest_setting(trial, cfg: Cfg):
    shared = trial.suggest_float("floor", 0.0, 0.9)
    floors = dict(cfg.floors)
    floors.update({c: trial.suggest_float(f"floor_{c}", 0.0, 0.9)
                   for c in cfg.tune_floor_classes})
    alpha = trial.suggest_float("alpha", 0.0, 1.0)
    params = dict(cfg.params)
    params.update(models.suggest(cfg, trial))
    return Setting(floors, shared, alpha, params)

def score_rows(meta, babies, cfg: Cfg):
    m = meta["baby"].isin(set(babies)).to_numpy()
    if cfg.train_tasks:
        m = m & meta["task"].isin(set(cfg.train_tasks)).to_numpy()
    m = m & (meta["ratio"].to_numpy() >= cfg.tune_score_ratio)
    return np.flatnonzero(m)

def tune_scale(idx, scale, babies, inner, classes, cfg: Cfg, seed):
    """ Tunes each scale of the model using Optuna"""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tab = idx.tabs[scale]
    y = tab.meta["y"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    labels = [i for i, c in enumerate(classes) if cfg.null_in_macro or c != NULL]
    folds = []
    for j in sorted(set(inner.values())):
        held = [b for b, f in inner.items() if f == j]
        fit_b = [b for b in babies if b not in set(held)]
        sel = fit_selector(tab, scale, fit_b, classes, cfg, seed + j)
        folds.append((fit_b, sel, score_rows(tab.meta, held, cfg)))
    def objective(trial):
        st = suggest_setting(trial, cfg)
        sc = []
        for j, (fit_b, sel, te) in enumerate(folds):
            if not len(te):
                continue
            m = ScaleModel.fit(tab, scale, fit_b, classes, cfg, st, seed + j,
                               selector=sel, row_frac=cfg.tune_frac)
            pred = m.predict(tab, te).argmax(1)
            sc.append(f1_score(y[te], pred, labels=labels, average="macro",
                               zero_division=0))
            trial.report(float(np.mean(sc)), j)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(sc)) if sc else 0.0
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=1))
    study.enqueue_trial(_initial_params(cfg))
    study.optimize(objective, n_trials=cfg.n_trials)
    best = suggest_setting(optuna.trial.FixedTrial(study.best_params), cfg)
    return best, dict(score=study.best_value, params=study.best_params)

def _initial_params(cfg: Cfg):
    p = {"floor": cfg.floor_default, "alpha": cfg.class_alpha}
    p.update({f"floor_{c}": cfg.floors.get(c, cfg.floor_default)
              for c in cfg.tune_floor_classes})
    return p

def tune_settings(idx, babies, classes, cfg: Cfg, seed):
    """Split into inner folds and tune each scale"""
    ref = idx.tabs[cfg.ref_scale].meta
    inner = splits.inner_folds(babies, ref, classes, cfg, seed)
    out, notes = {}, {"inner_folds": inner}
    for s in cfg.scale_names():
        out[s], notes[s] = tune_scale(idx, s, babies, inner, classes, cfg, seed)
        print(f"[tune {s}] inner macro-F1 {notes[s]['score']:.4f}")
    return out, notes