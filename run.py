from __future__ import annotations
import argparse
import hashlib
import json
import os
import joblib
from . import data, score, splits
from .config import Cfg, load_cfg
from .pipeline import Index, fit_quick, fit_router

STAGES = ("preprocess", "features", "split", "fit", "score")

RUNTIME_ONLY = ("raw_dir", "proc_dir", "feat_dir", "out_dir", "scratch", "workers",
                "win_chunk", "ram_budget_gb", "predict_chunk", "tiou")

def fingerprint(cfg: Cfg):
    model = {k: v for k, v in cfg.to_dict().items() if k not in RUNTIME_ONLY}
    return hashlib.sha1(json.dumps(model, sort_keys=True, default=str).encode()).hexdigest()[:12]


def out(cfg, name):
    return os.path.join(cfg.out_dir, name)


def load_index(cfg: Cfg):
    data.check_target_map(cfg)
    tabs = {s: data.load_scale(cfg, s) for s in cfg.scale_names()}
    recs = set().union(*(set(t.meta["rec"]) for t in tabs.values()))
    return Index(tabs, data.load_frames(cfg, sorted(recs)))


def stage_split(cfg, idx, classes):
    meta = idx.tabs[cfg.ref_scale].meta
    sp = splits.make_split(meta, classes, cfg)
    splits.check(sp)
    splits.save(out(cfg, "split.json"), sp)
    rep = splits.report(sp, meta, classes, cfg)
    rep.to_csv(out(cfg, "split_report.csv"), index=False)
    print(rep.to_string(index=False))
    return sp


def stage_fit(cfg, idx, classes, sp):
    router = (fit_quick if cfg.quick else fit_router)(idx, sp, classes, cfg)
    joblib.dump(dict(router=router, classes=classes, split=sp, cfg=cfg.to_dict(),
                     fingerprint=fingerprint(cfg)), out(cfg, "router.joblib"))
    return router


def stage_score(cfg, idx, classes, sp, router):
    recs = idx.recordings({b for b in idx.baby_of.values() if router.can_predict(b)})
    pred = score.predict_all(router, idx, recs, classes, cfg, sp)
    score.segments_table(pred, classes).to_csv(out(cfg, "segments.csv"), index=False)
    summary, per_class, ward = score.score(pred, classes, cfg)
    summary.to_csv(out(cfg, "scores.csv"), index=False)
    per_class.to_csv(out(cfg, "scores_per_class.csv"), index=False)
    ward.to_csv(out(cfg, "ward.csv"))
    print(summary.round(4).to_string(index=False))
    return summary


def load_router(cfg, classes, sp):
    b = joblib.load(out(cfg, "router.joblib"))
    if b["fingerprint"] != fingerprint(cfg):
        raise ValueError("router.joblib was fitted under a different config; rerun --stage fit")
    if b["classes"] != classes:
        raise ValueError("class list differs from the fitted router")
    if b["split"] != sp:
        raise ValueError("split.json differs from the split the router was fitted on")
    return b["router"]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="imu4")
    ap.add_argument("--config", default=None)
    ap.add_argument("--stage", nargs="+", default=["split", "fit", "score"],
                    choices=STAGES)
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config)
    for d in (cfg.proc_dir, cfg.feat_dir, cfg.out_dir):
        os.makedirs(d, exist_ok=True)
    with open(out(cfg, "config_used.json"), "w") as f:
        json.dump(cfg.to_dict(), f, indent=1, default=str)

    if "preprocess" in a.stage:
        from . import preprocess
        preprocess.run(cfg)
    if "features" in a.stage:
        from . import features
        features.run(cfg, data.class_universe_from_processed(cfg))
        data.save_target_map(cfg)
    if not {"split", "fit", "score"} & set(a.stage):
        return
    idx = load_index(cfg)
    classes = data.class_universe(idx.tabs)
    print(f"classes ({len(classes)}): {classes}")
    sp = stage_split(cfg, idx, classes) if "split" in a.stage \
        else splits.load(out(cfg, "split.json"))
    splits.check(sp)
    router = stage_fit(cfg, idx, classes, sp) if "fit" in a.stage \
        else load_router(cfg, classes, sp)
    if "score" in a.stage:
        stage_score(cfg, idx, classes, sp, router)


if __name__ == "__main__":
    main()