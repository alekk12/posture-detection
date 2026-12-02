from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

def window_metrics(y, pred, classes, weights=None, null_idx=None, null_in_macro=False):
    """Calculates precision, recall, F1, macro F1"""
    k = len(classes)
    lab = list(range(k))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=lab, average=None, zero_division=0, sample_weight=weights)
    keep = [i for i in lab if (null_in_macro or i != null_idx) and s[i] > 0]
    df = pd.DataFrame(dict(cls=classes, support=s, precision=p, recall=r, f1=f))
    return (df, float(np.mean(f[keep])) if keep else 0.0)

def confusion(y, pred, classes):
    cm = confusion_matrix(y, pred, labels=list(range(len(classes))))
    return pd.DataFrame(cm, index=classes, columns=classes)

def iou(a, b):
    lo = max(a[0], b[0])
    hi = min(a[1], b[1])
    inter = max(0.0, hi - lo)
    union = a[1] - a[0] + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0

def match(gt, pr, tau):
    """one to one matching of predicted segments, works best when bouts are not fragmented"""
    cand = sorted(((iou(g[1:], p[1:]), i, j) for i, g in enumerate(gt) for j, p in enumerate(pr) if g[0] == p[0] and iou(g[1:], p[1:]) >= tau), key=lambda t: -t[0])
    ug, up, pairs = (set(), set(), [])
    for v, i, j in cand:
        if i in ug or j in up:
            continue
        ug.add(i)
        up.add(j)
        pairs.append((i, j, v))
    return (pairs, [i for i in range(len(gt)) if i not in ug], [j for j in range(len(pr)) if j not in up])

def segmental_f1(gt_segs, pr_segs, classes, taus=(0.1, 0.25, 0.5), null_idx=None, null_in_macro=False):
    rows = []
    for tau in taus:
        tp = np.zeros(len(classes))
        fp = np.zeros(len(classes))
        fn = np.zeros(len(classes))
        for r in gt_segs:
            g = [s for s in gt_segs[r] if s[0] != null_idx]
            p = [s for s in pr_segs.get(r, []) if s[0] != null_idx]
            pairs, ug, up = match(g, p, tau)
            for i, j, _ in pairs:
                tp[g[i][0]] += 1
            for i in ug:
                fn[g[i][0]] += 1
            for j in up:
                fp[p[j][0]] += 1
        pr = tp / np.clip(tp + fp, 1e-09, None)
        rc = tp / np.clip(tp + fn, 1e-09, None)
        f1 = 2 * pr * rc / np.clip(pr + rc, 1e-09, None)
        keep = [i for i in range(len(classes)) if (null_in_macro or i != null_idx) and tp[i] + fn[i] > 0]
        for i, c in enumerate(classes):
            rows.append(dict(tiou=tau, cls=c, n_gt=int(tp[i] + fn[i]), n_pred=int(tp[i] + fp[i]), precision=pr[i], recall=rc[i], f1=f1[i]))
        rows.append(dict(tiou=tau, cls='__macro__', n_gt=int((tp + fn).sum()), n_pred=int((tp + fp).sum()), precision=np.nan, recall=np.nan, f1=float(np.mean(f1[keep])) if keep else 0.0))
    return pd.DataFrame(rows)

def ward_events(gt, pr, null_idx=None):

    def ov(a, b):
        return min(a[2], b[2]) - max(a[1], b[1]) > 0 and a[0] == b[0]
    gt = [g for g in gt if g[0] != null_idx]
    pr = [p for p in pr if p[0] != null_idx]
    gi = [[j for j, p in enumerate(pr) if ov(g, p)] for g in gt]
    pi = [[i for i, g in enumerate(gt) if ov(g, p)] for p in pr]
    res = dict(C=0, D=0, F=0, M=0, FM=0, I=0, Cp=0, Fp=0, Mp=0, FMp=0)
    for i, hits in enumerate(gi):
        if not hits:
            res['D'] += 1
            continue
        frag = len(hits) > 1
        merged = any((len(pi[j]) > 1 for j in hits))
        res['FM' if frag and merged else 'F' if frag else 'M' if merged else 'C'] += 1
    for j, hits in enumerate(pi):
        if not hits:
            res['I'] += 1
            continue
        merged = len(hits) > 1
        frag = any((len(gi[i]) > 1 for i in hits))
        res['FMp' if frag and merged else 'Fp' if frag else 'Mp' if merged else 'Cp'] += 1
    res['n_gt'] = len(gt)
    res['n_pred'] = len(pr)
    return res

def ward_table(gt_segs, pr_segs, null_idx=None):
    acc = None
    for r in gt_segs:
        d = ward_events(gt_segs[r], pr_segs.get(r, []), null_idx)
        acc = d if acc is None else {k: acc[k] + v for k, v in d.items()}
    return pd.Series(acc or {})