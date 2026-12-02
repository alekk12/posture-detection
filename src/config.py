from __future__ import annotations
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, Optional, Tuple

FS = 60.0
NULL = "__null__"
PLACEMENTS = ("infanttrunkmid", "infanttrunkleft", "infantleftleg",
              "infantrightleg", "infantleftarm", "infantrightarm")
CODE = {"infanttrunkmid": "trunkmid", "infanttrunkleft": "trunkleft",
        "infantleftleg": "lleg", "infantrightleg": "rleg",
        "infantleftarm": "larm", "infantrightarm": "rarm"}
BILATERAL = (("infantleftleg", "infantrightleg"),
             ("infantleftarm", "infantrightarm"),
             ("infanttrunkmid", "infanttrunkleft"))

META_COLS = ("baby", "timepoint", "task", "rec", "start", "end",
             "position", "ratio", "n_samp")

@dataclass
class Cfg:
    raw_dir: str = "./data/raw"
    proc_dir: str = "./data/processed"
    feat_dir: str = "./data/features"
    out_dir: str = "./data/out"
    scratch: str = "./data/scratch"
    scales: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "1s": (1.0, 0.25),
         "2s": (2.0, 1.0), 
         "8s": (8.0, 4.0)})
    ref_scale: str = "1s"
    min_frac: float = 0.90
    #target map has to be established in conf.json, handles what is dropped merged kept
    target_map: Dict[str, Optional[str]] = field(default_factory=dict)
    test_frac: float = 0.15
    n_folds: int = 5
    n_inner: int = 3
    min_class_per_fold: int = 3
    train_tasks: Tuple[str, ...] = ("train_task",)
    seed: int = 42
    floor_default: float = 0.30
    floors: Dict[str, float] = field(default_factory=dict)
    min_weight: float = 0.05
    class_alpha: float = 1.0
    train_decim: Dict[str, int] = field(default_factory=lambda: {
        "1s": 6, "2s": 2, "8s": 1})
    train_cap: Optional[int] = 40_000
    es_frac: float = 0.25
    backend: str = "catboost"
    params: Dict = field(default_factory=dict)
    cb_params: Dict = field(default_factory=lambda: dict(
        loss_function="MultiClass", iterations=3000, depth=6,
        learning_rate=0.06, l2_leaf_reg=10.0, min_data_in_leaf=200,
        border_count=32, boosting_type="Plain", bootstrap_type="Bernoulli",
        subsample=0.8, od_type="Iter", od_wait=100, use_best_model=True,
        task_type="GPU", devices="0", thread_count=-1, verbose=False,
        allow_writing_files=False))
    predict_chunk: int = 200_000
    #selection params
    sel_max_nan: float = 0.5
    sel_min_var: float = 1e-10
    sel_min_unique: int = 3
    sel_sample_rows: int = 20_000
    sel_redundancy: str = "spearman"
    sel_r_thresh: float = 0.95
    sel_mi_thresh: float = 0.85
    sel_nbins: int = 16
    sel_max_features: int = 1200
    sel_per_class: int = 40
    #tuning params
    quick: bool = False
    tune: bool = False
    n_trials: int = 40
    tune_frac: float = 0.35
    tune_floor_classes: Tuple[str, ...] = ()
    tune_score_ratio: float = 0.9
    fusion: str = "fixed"
    fuse_weights: Dict[str, float] = field(default_factory=dict)
    kernel: str = "triangular"
    w_l2: float = 1e-3
    fuse_max_frames: int = 400_000
    decoder: str = "fixed"
    stickiness: float = 0.995
    min_segment_s: float = 0.3
    max_gap_s: float = 0.5
    dur_pct: float = 5.0
    tiou: Tuple[float, ...] = (0.1, 0.25, 0.5)
    null_in_macro: bool = False
    workers: int = max(1, (os.cpu_count() or 4) - 1)
    win_chunk: int = 256
    ram_budget_gb: float = 12.0

    def scale_names(self):
        return list(self.scales)

    def nominal(self, s):
        w, _ = self.scales[s]
        return int(round(w * FS)) + 1

    def to_dict(self):
        return asdict(self)


def load_cfg(path: Optional[str] = None, **over) -> Cfg:
    cfg = Cfg()
    raw = {}
    if path:
        with open(path) as f:
            text = f.read()
        if path.endswith((".yaml", ".yml")):
            import yaml
            raw = yaml.safe_load(text) or {}
        else:
            raw = json.loads(text)
    raw.update(over)
    known = set(cfg.to_dict())
    bad = sorted(set(raw) - known)
    if bad:
        raise ValueError(f"unknown config keys: {bad}")
    for k, v in raw.items():
        if isinstance(getattr(cfg, k), tuple) and isinstance(v, list):
            v = tuple(v)
        setattr(cfg, k, v)
    for k in ("fusion", "decoder", "backend", "sel_redundancy"):
        check_choice(k, getattr(cfg, k))
    return cfg

#choices can be easily expanded, different backends such as hgb

CHOICES = {"fusion": ("fixed", "fitted"),
           "decoder": ("argmax", "fixed", "learned"),
           "backend": ("catboost"),
           "sel_redundancy": ("none", "spearman", "mi")}


def check_choice(key, value):
    if value not in CHOICES[key]:
        raise ValueError(f"{key}={value!r}; choose one of {CHOICES[key]}")