from __future__ import annotations
import os
import re
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from .config import FS, NULL, PLACEMENTS, Cfg

STEM = re.compile('^(?P<baby>[^_]+)_(?P<timepoint>[^_]+)_(?P<task>[^_.]+)')

def parse_stem(stem: str):
    """Split STEM into baby, timepoint, task"""
    m = STEM.match(stem)
    if not m:
        raise ValueError(f'stem {stem!r} is not {{baby}}_{{timepoint}}_{{task}}')
    return (m.group('baby'), m.group('timepoint'), m.group('task'))

def _sos(cut, fs, btype, order=2):
    """Butterworth filter"""
    return butter(order, cut / (0.5 * fs), btype=btype, output='sos')

def fill_nonfinite(M: np.ndarray):
    """Interpolate non finite values such as NaNs"""
    M = np.array(M, np.float64)
    t = np.arange(len(M))
    for j in range(M.shape[1]):
        ok = np.isfinite(M[:, j])
        if ok.all():
            continue
        M[:, j] = np.interp(t, t[ok], M[ok, j]) if ok.any() else 0.0
    return M

def split_ac_dc(M: np.ndarray, cut=2.0, fs=FS):
    """Splits signal into low pass and high pass"""
    lo = _sos(cut, fs, 'low')
    hi = _sos(cut, fs, 'high')
    F = fill_nonfinite(M)
    return (sosfiltfilt(lo, F, axis=0).astype(np.float32), sosfiltfilt(hi, F, axis=0).astype(np.float32))

def frozen(X: np.ndarray, min_len: int):
    """Detects dead sensors"""
    same = np.r_[False, (np.diff(X, axis=0) == 0).all(axis=1)]
    start = np.flatnonzero(~same)
    end = np.r_[start[1:], len(X)]
    out = np.zeros(len(X), bool)
    for a, b in zip(start, end):
        if b - a >= min_len:
            out[a:b] = True
    return out

def label_frames(times: np.ndarray, ev: pd.DataFrame, drop: set) -> np.ndarray:
    """Add class labels from events data for all samples in times"""
    lab = np.full(len(times), NULL, dtype=object)
    if ev is None or not len(ev):
        return lab
    ev = ev.sort_values('start')
    a = np.searchsorted(times, ev['start'].to_numpy(), side='left')
    b = np.searchsorted(times, ev['end'].to_numpy(), side='right')
    for lo, hi, t in zip(a, b, ev['type'].to_numpy()):
        if hi > lo and t not in drop:
            lab[lo:hi] = t
    return lab

def parse_id(value):
    """Split file id into baby,timepoint,task. TO DO add error handling, skip files that do not have 3"""
    parts = str(value).split('_')
    if len(parts) < 3:
        return (parts[0], None, None)
    return (parts[0], parts[1], parts[2])

def _id_shape(series):
    n = series.astype(str).str.split('_').str.len()
    return (int(n.min()), int(n.max()))

def _events_for(ev_all, baby, timepoint, task):
    """Select events for given baby timepoitn task"""
    if ev_all is None or not len(ev_all):
        return (None, '')
    m = ev_all['baby'].astype(str) == str(baby)
    used = ['baby']
    for col, val in (('timepoint', timepoint), ('task', task)):
        if col not in ev_all.columns or val is None:
            continue
        have = ev_all.loc[m, col]
        if have.notna().any():
            m = m & (ev_all[col].astype(str) == str(val))
            used.append(col)
    sub = ev_all.loc[m]
    warn = ''
    if len(sub) and 'task' not in used:
        warn = 'events carry no task id'
    return (sub, warn)

def check_events(sub, times, rec):
    """Print warning for mismatch between signal/event"""
    msgs = []
    if sub is None or not len(sub):
        return ['no events matched']
    dur = float(times[-1] - times[0])
    over = float(sub['end'].max()) - dur
    if over > 1.0:
        msgs.append(f'events run {over:.0f}s past the {dur:.0f}s recording -- likely attached to the wrong recording')
    if float(sub['start'].min()) < -1.0:
        msgs.append('negative event start')
    return msgs

def _one(args):
    """Process one recording"""
    path, ev_all, cfg, excluded = args
    stem = os.path.basename(path).split('.')[0].replace('_data', '')
    baby, timepoint, task = parse_stem(stem)
    df = pd.read_csv(path, delimiter='\t')
    t = df['times'].to_numpy(float) / 1000.0 if 'times' in df else df['times [s]'].to_numpy(float)
    order = np.argsort(t, kind='mergesort')
    df, t = (df.iloc[order].reset_index(drop=True), t[order])
    acc_cols = [c for c in df.columns if 'Acc' in c]
    drop_cols = [c for c in ('times', 'ParenthandL', 'ParenthandR') if c in df.columns]
    keep = np.ones(len(df), bool)
    out = {'times [s]': t.astype(np.float32)}
    A = df[acc_cols].to_numpy(np.float32)
    dc, ac = split_ac_dc(A, fs=FS)
    for i, c in enumerate(acc_cols):
        out[c] = A[:, i]
        out['DC_' + c] = dc[:, i]
        out['AC_' + c] = ac[:, i]
    for c in df.columns:
        if c not in acc_cols and c not in drop_cols and (c != 'times [s]'):
            out[c] = df[c].to_numpy()
    for p in PLACEMENTS:
        cols = [f'Acc_{ax}_{p}' for ax in 'XYZ']
        if not all((c in df.columns for c in cols)):
            continue
        X = df[cols].to_numpy(np.float32)
        finite = np.isfinite(X).all(axis=1)
        keep &= finite
        mod = np.sqrt((X ** 2).sum(axis=1)).astype(np.float32)
        mdc, mac = split_ac_dc(mod[:, None], fs=FS)
        out[f'Acc_module_{p}'] = mod
        out[f'DC_Acc_module_{p}'] = mdc[:, 0]
        out[f'AC_Acc_module_{p}'] = mac[:, 0]
        out[f'roll_{p}'] = np.arctan2(X[:, 1], X[:, 2]).astype(np.float32)
        out[f'pitch_{p}'] = np.arctan2(-X[:, 0], np.hypot(X[:, 1], X[:, 2])).astype(np.float32)
        keep &= ~frozen(X, int(FS))
    ev, warn = _events_for(ev_all, baby, timepoint, task)
    notes = check_events(ev, t, stem)
    out['position'] = label_frames(t, ev, excluded)
    res = pd.DataFrame(out)
    res = res.loc[keep].reset_index(drop=True)
    if res.empty:
        return f'{stem}: empty after quality mask'
    res.insert(0, 'baby', baby)
    res.insert(1, 'timepoint', timepoint)
    res.insert(2, 'task', task)
    res.insert(3, 'rec', stem)
    dst = os.path.join(cfg.proc_dir, f'{stem}.parquet')
    res.to_parquet(dst, compression='zstd', index=False)
    n_lab = int((res['position'].to_numpy() != NULL).sum())
    msg = f'{stem}: {len(res)} frames, {n_lab} labelled ({n_lab / len(res):.0%})'
    for w in ([warn] if warn else []) + notes:
        msg += f'\n    [warn] {stem}: {w}'
    return msg

def load_events(raw_dir: str):
    """Create data frame with events in all recordings"""
    files = [f for f in os.listdir(raw_dir) if 'events' in f]
    if not files:
        return None
    frames = []
    for f in files:
        d = pd.read_csv(os.path.join(raw_dir, f), delimiter='\t')
        if not len(d):
            continue
        fb = ft = fk = None
        try:
            fb, ft, fk = parse_stem(os.path.basename(f).split('.')[0].replace('_events', ''))
        except ValueError:
            pass
        if 'baby' in d.columns:
            lo, hi = _id_shape(d['baby'])
            if hi > 2:
                print(f'[warn] {f}: `baby` has up to {hi} fields; expected {{baby}} or {{baby}}_{{timepoint}}')
            ids = d['baby'].map(parse_id)
            d['baby'] = [i[0] for i in ids]
            col_tp = [i[1] for i in ids]
        else:
            d['baby'] = fb
            col_tp = [None] * len(d)
        d['timepoint'] = [c if c is not None else ft for c in col_tp]
        d['task'] = fk
        d['src'] = f
        frames.append(d)
    if not frames:
        return None
    ev = pd.concat(frames, ignore_index=True)
    if 'latency' in ev and 'duration' in ev:
        ev['start'] = ev['latency'].astype(float)
        ev['end'] = ev['start'] + ev['duration'].astype(float)
    ev = ev[ev['type'].astype(str) != 'claps']
    got = [c for c in ('baby', 'timepoint', 'task') if ev[c].notna().any()]
    print(f'[events] {len(ev)} rows from {len(frames)} file(s); identity levels available: {got}')
    return ev

def run(cfg: Cfg, excluded=('claps', 'undefined')):
    """Preprocess recordings in parellel, fallback to workers=1"""
    os.makedirs(cfg.proc_dir, exist_ok=True)
    ev = load_events(cfg.raw_dir)
    files = sorted((os.path.join(cfg.raw_dir, f) for f in os.listdir(cfg.raw_dir) if f.endswith(('.txt', '.csv')) and 'events' not in f))
    args = [(f, ev, cfg, set(excluded)) for f in files]
    if cfg.workers == 1:
        for a in args:
            print(_one(a))
    else:
        with ProcessPoolExecutor(cfg.workers) as ex:
            for r in ex.map(_one, args):
                print(r)