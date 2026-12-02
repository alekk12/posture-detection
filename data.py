from __future__ import annotations
import glob
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import List
import numpy as np
import pandas as pd
from .config import META_COLS, NULL, Cfg

@dataclass
class Table:
    meta: pd.DataFrame
    X: np.ndarray
    cols: List[str]

def _pq():
    import pyarrow.parquet as pq
    return pq

def feature_columns(files):
    ref = None
    for f in files:
        cols = [c for c in _pq().ParquetFile(f).schema.names
                if c not in META_COLS and not c.startswith("SOFT_")]
        if ref is None:
            ref, first = cols, f
        elif cols != ref:
            raise ValueError(f"column mismatch: {os.path.basename(f)} vs "
                             f"{os.path.basename(first)}")
    return ref

def load_scale(cfg: Cfg, scale: str) -> Table:
    files = sorted(glob.glob(os.path.join(cfg.feat_dir, scale, "*.parquet")))
    if not files:
        raise FileNotFoundError(f"no parquet under {cfg.feat_dir}/{scale}")
    cols = feature_columns(files)
    counts = [_pq().ParquetFile(f).metadata.num_rows for f in files]
    n, p = int(sum(counts)), len(cols)
    gb = n * p * 4 / 1024 ** 3
    if gb > cfg.ram_budget_gb:
        os.makedirs(cfg.scratch, exist_ok=True)
        X = np.memmap(os.path.join(cfg.scratch, f"X_{scale}.f32"), np.float32,
                      "w+", shape=(n, p))
    else:
        X = np.empty((n, p), np.float32)
    offs = np.concatenate([[0], np.cumsum(counts)])
    metas = [None] * len(files)
    def fill(i):
        d = pd.read_parquet(files[i])
        X[offs[i]:offs[i] + len(d)] = d[cols].to_numpy(np.float32)
        metas[i] = d[[c for c in META_COLS if c in d.columns]].copy()
    with ThreadPoolExecutor(min(8, cfg.workers)) as ex:
        list(ex.map(fill, range(len(files))))
    meta = pd.concat(metas, ignore_index=True)
    print(f"[{scale}] {n:,} rows x {p} features = {gb:.2f} GB")
    return Table(tidy_meta(meta), X, cols)

def map_labels(values, cfg: Cfg):
    raw = pd.Series(values, dtype=object)
    raw = raw.where(raw.notna(), NULL).astype(str)
    if not cfg.target_map:
        return raw.to_numpy()
    return raw.map(lambda v: cfg.target_map.get(v, v) or NULL).to_numpy()

def tidy_meta(meta):
    meta = meta.copy()
    for c in ("baby", "rec", "task", "timepoint"):
        meta[c] = meta[c].astype(str)
    meta["y"] = meta["position"].where(meta["position"].notna(), NULL).astype(str)
    return meta

def class_universe(tables) -> List[str]:
    seen = set()
    for t in tables.values():
        seen |= set(t.meta["y"])
    return sorted(seen - {NULL}) + [NULL]

def decimate(meta, k):
    if k <= 1:
        return np.ones(len(meta), bool)
    o = np.lexsort((meta["start"].to_numpy(), meta["rec"].to_numpy()))
    r = meta["rec"].to_numpy()[o]
    new = np.r_[True, r[1:] != r[:-1]]
    pos = np.arange(len(r))
    rank = np.empty(len(meta), np.int64)
    rank[o] = pos - np.maximum.accumulate(np.where(new, pos, 0))
    return (rank % k) == 0

def cap_per_class(idx, y, cap, seed):
    if not cap:
        return np.asarray(idx)
    rng = np.random.default_rng(seed)
    idx = np.asarray(idx)
    out = []
    for c in np.unique(y[idx]):
        m = idx[y[idx] == c]
        out.append(m if len(m) <= cap else rng.choice(m, cap, replace=False))
    return np.sort(np.concatenate(out)) if out else idx

@dataclass
class Frames:
    times: np.ndarray
    y: np.ndarray

def load_frames(cfg: Cfg, recs):
    out = {}
    for r in recs:
        d = pd.read_parquet(os.path.join(cfg.proc_dir, f"{r}.parquet"),
                            columns=["times [s]", "position"])
        out[r] = Frames(d["times [s]"].to_numpy(np.float64), map_labels(d["position"], cfg))
    return out

def in_span(frames: Frames, meta):
    return (frames.times >= meta["start"].min()) & (frames.times <= meta["end"].max())

def frame_codes(frames: Frames, classes):
    ci = {c: i for i, c in enumerate(classes)}
    return np.array([ci.get(v, ci[NULL]) for v in frames.y], np.int32)

def class_universe_from_processed(cfg: Cfg) -> List[str]:
    seen = set()
    for f in sorted(glob.glob(os.path.join(cfg.proc_dir, "*.parquet"))):
        seen |= set(map_labels(_pq().read_table(f, columns=["position"])["position"].to_pylist(), cfg))
    return sorted(seen - {NULL}) + [NULL]

def target_map_path(cfg: Cfg):
    return os.path.join(cfg.feat_dir, "target_map.json")

def save_target_map(cfg: Cfg):
    with open(target_map_path(cfg), "w") as f:
        json.dump(cfg.target_map, f, indent=1, sort_keys=True)

def check_target_map(cfg: Cfg):
    if not os.path.exists(target_map_path(cfg)):
        save_target_map(cfg)
    with open(target_map_path(cfg)) as f:
        used = json.load(f)
    if used != cfg.target_map:
        raise ValueError("target_map differs from the one the features were extracted with; "
                         "rerun --stage features")