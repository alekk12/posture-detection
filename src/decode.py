from __future__ import annotations
import numpy as np
from .config import FS
EPS = 1e-12

def runs(path):
    p = np.asarray(path)
    if not len(p):
        return []
    ch = np.flatnonzero(np.diff(p)) + 1
    return list(zip(np.r_[0, ch], np.r_[ch, len(p)]))

def segments(path, t):
    return [(int(path[a]), float(t[a]), float(t[min(b, len(t) - 1)]))
            for a, b in runs(path)]
def viterbi(logp, logA):
    """Ddecode using probabilties and transition matrix"""
    T, K = logp.shape
    dp = np.empty((T, K))
    bp = np.empty((T, K), np.int32)
    dp[0] = logp[0]
    for t in range(1, T):
        m = dp[t - 1][:, None] + logA
        bp[t] = m.argmax(0)
        dp[t] = m.max(0) + logp[t]
    path = np.empty(T, np.int32)
    path[-1] = dp[-1].argmax()
    for t in range(T - 1, 0, -1):
        path[t - 1] = bp[t, path[t]]
    return path

def enforce_min_duration(path, logp, min_dur):
    """Merge short bouts, below annotator accuracy, into the most likely neighbor"""
    p = path.copy()
    for _ in range(len(p)):
        rr = runs(p)
        bad = [(b - a, a, b) for a, b in rr if (b - a) < min_dur[p[a]] and len(rr) > 1]
        if not bad:
            break
        _, a, b = min(bad)
        cand = [c for c in ((p[a - 1] if a > 0 else -1), (p[b] if b < len(p) else -1)) if c >= 0]
        p[a:b] = max(cand, key=lambda c: logp[a:b, c].sum())
    return p

def close_gaps(path, max_gap, null_idx):
    """Fill short gaps between bouts"""
    if max_gap <= 0:
        return path
    p = path.copy()
    rr = runs(p)
    for i in range(1, len(rr) - 1):
        a, b = rr[i]
        prev, nxt = p[rr[i - 1][0]], p[rr[i + 1][0]]
        if p[a] == null_idx and (b - a) <= max_gap and prev == nxt != null_idx:
            p[a:b] = prev
    return p

def fixed_transitions(k, stick):
    A = np.full((k, k), (1.0 - stick) / max(k - 1, 1))
    np.fill_diagonal(A, stick)
    return A

def learned_transitions(seqs, k, smooth=1.0):
    A = np.full((k, k), smooth)
    for s in seqs:
        s = np.asarray(s)
        np.add.at(A, (s[:-1], s[1:]), 1.0)
    return A / A.sum(1, keepdims=True)

def learned_min_dur(seqs, k, pct):
    acc = {c: [] for c in range(k)}
    for s in seqs:
        for a, b in runs(s):
            acc[int(s[a])].append(b - a)
    return np.array([max(1, int(0.5 * np.percentile(acc[c], pct))) if acc[c] else 1
                     for c in range(k)], int)

class Decoder:
    def __init__(self, mode, k, null_idx, A=None, min_dur=None, max_gap=0):
        self.mode, self.k, self.null_idx = mode, k, null_idx
        self.logA = None if A is None else np.log(np.clip(A, EPS, None))
        self.min_dur = np.ones(k, int) if min_dur is None else np.asarray(min_dur, int)
        self.max_gap = max_gap
    @classmethod
    def build(cls, cfg, k, null_idx, seqs=()):
        hz = FS
        gap = int(round(cfg.max_gap_s * hz))
        if cfg.decoder == "argmax":
            return cls("argmax", k, null_idx)
        if cfg.decoder == "fixed":
            md = np.full(k, max(1, int(round(cfg.min_segment_s * hz))))
            return cls("fixed", k, null_idx, fixed_transitions(k, cfg.stickiness), md, gap)
        return cls("learned", k, null_idx, learned_transitions(seqs, k),
                   learned_min_dur(seqs, k, cfg.dur_pct), gap)
    def __call__(self, P):
        if self.mode == "argmax":
            return P.argmax(1).astype(np.int32)
        logp = np.log(np.clip(P, EPS, None))
        path = viterbi(logp, self.logA)
        path = enforce_min_duration(path, logp, self.min_dur)
        return close_gaps(path, self.max_gap, self.null_idx)