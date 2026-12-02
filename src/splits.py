from __future__ import annotations
import json
import os
from collections import defaultdict
import numpy as np
import pandas as pd
from .config import NULL, Cfg

def baby_table(meta: pd.DataFrame, classes, cfg: Cfg):
    named = [c for c in classes if c != NULL]
    ci = {c: i for i, c in enumerate(named)}
    babies = sorted(set(meta["baby"].astype(str)))
    per = defaultdict(lambda: np.zeros(len(named)))
    use = meta["y"] != NULL
    if cfg.train_tasks:
        use &= meta["task"].isin(set(cfg.train_tasks))
    for b, y in zip(meta.loc[use, "baby"].astype(str), meta.loc[use, "y"]):
        per[b][ci[y]] += 1
    return babies, np.stack([per[b] for b in babies])

def _cpsat(P, fracs, min_per, seed, timeout=60.0):
    """Splits data into folds, rare classes have to be in every fold"""
    try:
        from ortools.sat.python import cp_model
    except ImportError:
        return None
    n, k = P.shape
    T = P.sum(0)
    m = cp_model.CpModel()
    x = {(i, s): m.NewBoolVar(f"x{i}_{s}") for i in range(n)
         for s in range(len(fracs))}
    for i in range(n):
        m.AddExactlyOne(x[i, s] for s in range(len(fracs)))
    dev = []
    scale = 100.0 * np.sqrt(max(T.max(), 1.0))
    for s, fr in enumerate(fracs):
        for c in range(k):
            if T[c] <= 0:
                continue
            got = sum(int(P[i, c]) * x[i, s] for i in range(n))
            carriers = [i for i in range(n) if P[i, c] > 0]
            need = min(min_per, int(fr * len(carriers)))
            if need:
                m.Add(sum(x[i, s] for i in carriers) >= need)
            d = m.NewIntVar(0, int(T[c]), f"d{s}_{c}")
            m.Add(d >= got - int(fr * T[c]))
            m.Add(d >= int(fr * T[c]) - got)
            dev.append(max(1, int(scale / np.sqrt(T[c]))) * d)
    m.Minimize(sum(dev))
    sol = cp_model.CpSolver()
    sol.parameters.max_time_in_seconds = timeout
    sol.parameters.num_search_workers = 8
    sol.parameters.random_seed = seed
    if sol.Solve(m) not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    return np.array([next(s for s in range(len(fracs)) if sol.Value(x[i, s]))
                     for i in range(n)])

def _greedy(P, fracs, seed):
    """Greedy fallback for splitting the data if cpsat cannot be download"""
    T = P.sum(0)
    w = 1.0 / np.sqrt(np.maximum(T, 1.0))
    A = np.zeros((len(fracs), P.shape[1]))
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(P)), -(P * w).sum(1)))
    out = np.empty(len(P), int)
    for i in order:
        need = np.maximum(np.asarray(fracs)[:, None] * T - A, 0.0)
        fill = (w * np.minimum(P[i], need)).sum(1)
        over = (w * np.maximum(P[i] - need, 0.0)).sum(1)
        s = int(np.argmax(fill - 0.25 * over))
        out[i] = s
        A[s] += P[i]
    return out

def assign(P, fracs, min_per, seed):
    fr = np.asarray(fracs, float) / np.sum(fracs)
    a = _cpsat(P, fr, min_per, seed)
    return (a, "cp-sat") if a is not None else (_greedy(P, fr, seed), "greedy")

def group_folds(babies, P, n_folds, min_per, seed):
    a, _ = assign(P, [1.0] * n_folds, min_per, seed)
    return {b: int(f) for b, f in zip(babies, a)}

def make_split(meta, classes, cfg: Cfg):
    babies, P = baby_table(meta, classes, cfg)
    side, how = assign(P, [1 - cfg.test_frac, cfg.test_frac],
                       cfg.min_class_per_fold, cfg.seed)
    dev = [b for b, s in zip(babies, side) if s == 0]
    test = [b for b, s in zip(babies, side) if s == 1]
    Pd = P[[babies.index(b) for b in dev]]
    folds = group_folds(dev, Pd, cfg.n_folds, cfg.min_class_per_fold, cfg.seed)
    return dict(method=how, dev=dev, test=test, folds=folds)

def inner_folds(babies, meta, classes, cfg: Cfg, seed):
    sub = meta[meta["baby"].isin(set(babies))]
    bb, P = baby_table(sub, classes, cfg)
    return group_folds(bb, P, cfg.n_inner, cfg.min_class_per_fold, seed)

def report(split, meta, classes, cfg: Cfg):
    babies, P = baby_table(meta, classes, cfg)
    named = [c for c in classes if c != NULL]
    idx = {b: i for i, b in enumerate(babies)}
    rows = []
    groups = {"test": split["test"]}
    for k in sorted(set(split["folds"].values())):
        groups[f"fold{k}"] = [b for b, f in split["folds"].items() if f == k]
    for name, mem in groups.items():
        sub = P[[idx[b] for b in mem]] if mem else np.zeros((0, len(named)))
        rows.append(dict(group=name, babies=len(mem), rows=int(sub.sum()),
                         **{f"n_{c}": int(v) for c, v in zip(named, sub.sum(0))},
                         **{f"infants_{c}": int(v) for c, v in zip(named, (sub > 0).sum(0))}))
    return pd.DataFrame(rows)

def save(path, split):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(split, f, indent=1)

def load(path):
    with open(path) as f:
        s = json.load(f)
    s["folds"] = {str(b): int(f) for b, f in s["folds"].items()}
    return s

def check(split):
    dev, test = set(split["dev"]), set(split["test"])
    if dev & test:
        raise ValueError(f"infants on both sides: {sorted(dev & test)[:5]}")
    if set(split["folds"]) != dev:
        raise ValueError("fold map does not cover exactly the dev infants")
