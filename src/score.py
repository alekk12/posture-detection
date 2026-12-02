from __future__ import annotations
from collections import defaultdict
import numpy as np
import pandas as pd

from . import decode, evaluate
from .config import NULL, Cfg
from .pipeline import Index, Router, rec_labels

def goal_of(baby, split):
    """The pipeline has two goals, 
    goal1: predict on same subject, new task
    goal2: predict on new subject (heldout or completely new)"""
    if baby in split["folds"]:
        return "goal1_dev_routed"
    if baby in set(split["test"]):
        return "goal2_test"
    return "unseen_other"

def predict_all(router: Router, idx: Index, recs, classes, cfg: Cfg, split):
    out = {}
    for r in recs:
        grid, P, path = router.predict(idx, r, cfg)
        lab = rec_labels(idx, r, classes, cfg)
        out[r] = dict(grid=grid, P=P, path=path, lab=lab,
                      baby=idx.baby_of[r], task=idx.task_of[r],
                      goal=goal_of(idx.baby_of[r], split))
    return out

def segments_table(pred, classes):
    rows = []
    for r, d in pred.items():
        for c, a, b in decode.segments(d["path"], d["grid"]):
            rows.append(dict(rec=r, baby=d["baby"], task=d["task"], goal=d["goal"],
                             position=classes[c], start=round(a, 3), end=round(b, 3)))
    return pd.DataFrame(rows)

def score(pred, classes, cfg: Cfg):
    nidx = classes.index(NULL)
    groups = defaultdict(list)
    for r, d in pred.items():
        if (d["lab"] != nidx).any():
            groups[(d["goal"], d["task"])].append(r)
    summary, per_class, ward = [], [], []
    for (goal, task), recs in sorted(groups.items()):
        y = np.concatenate([pred[r]["lab"] for r in recs])
        row = dict(goal=goal, task=task, recs=len(recs),
                   babies=len({pred[r]["baby"] for r in recs}))
        for name, get in (("argmax", lambda d: d["P"].argmax(1)),
                          ("decoded", lambda d: d["path"])):
            p = np.concatenate([get(pred[r]) for r in recs])
            df, mac = evaluate.window_metrics(y, p, classes, None, nidx, cfg.null_in_macro)
            row[f"frame_f1_{name}"] = mac
            gt = {r: decode.segments(pred[r]["lab"], pred[r]["grid"]) for r in recs}
            pr = {r: decode.segments(get(pred[r]), pred[r]["grid"]) for r in recs}
            seg = evaluate.segmental_f1(gt, pr, classes, cfg.tiou, nidx, cfg.null_in_macro)
            for t in cfg.tiou:
                row[f"seg_f1_{name}@{t}"] = float(
                    seg.loc[(seg.cls == "__macro__") & (seg.tiou == t), "f1"].iloc[0])
            if name == "decoded":
                s5 = seg[(seg.tiou == max(cfg.tiou)) & (seg.cls != "__macro__")]
                per_class.append(df.assign(goal=goal, task=task)
                                 .merge(s5[["cls", "f1"]].rename(columns={"f1": "seg_f1"}),
                                        on="cls"))
                ward.append(evaluate.ward_table(gt, pr, nidx)
                            .rename(f"{goal}|{task}"))
        summary.append(row)
    return (pd.DataFrame(summary),
            pd.concat(per_class, ignore_index=True) if per_class else pd.DataFrame(),
            pd.concat(ward, axis=1) if ward else pd.DataFrame())