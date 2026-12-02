from __future__ import annotations
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from math import factorial as _fact
import numpy as np
import pandas as pd
from scipy.fft import rfft
from .config import BILATERAL, CODE, FS, NULL, PLACEMENTS, Cfg
from .data import map_labels
_trapezoid = getattr(np, 'trapezoid', None) or np.trapz
EPS = 1e-12

def _mag(a):
    return np.sqrt((a.astype(np.float32) ** 2).sum(-1))

def _demean(x):
    return x - x.mean(-1, keepdims=True)

def moments(x):
    """Mean, SD, skew, KURT for each window"""
    m = x.mean(-1)
    d = x - m[..., None]
    m2 = (d ** 2).mean(-1)
    m3 = (d ** 3).mean(-1)
    m4 = (d ** 4).mean(-1)
    c = np.clip(m2, EPS, None)
    return (m, np.sqrt(np.clip(m2, 0, None)), m3 / c ** 1.5, m4 / c ** 2 - 3.0)

def spectra(x, fs):
    """Spectral features"""
    B, N = x.shape
    X = np.abs(rfft(_demean(x), axis=-1))
    f = np.arange(X.shape[-1], dtype=np.float32) * (fs / N)
    p = X / np.clip(X.sum(-1, keepdims=True), EPS, None)
    pw = X ** 2
    pwn = pw / np.clip(pw.sum(-1, keepdims=True), EPS, None)
    ent = -(p * np.log(p + EPS)).sum(-1) / np.log(X.shape[-1])
    cen = (f * p).sum(-1)
    bw = np.sqrt(((f - cen[:, None]) ** 2 * p).sum(-1))
    cum = np.cumsum(pwn, axis=-1)
    roll = f[np.argmax(cum >= 0.85, axis=-1)]
    lo = pwn[:, f < 3.0].sum(-1)
    return dict(energy=pw.sum(-1), entropy=ent, centroid=cen, bandwidth=bw, rolloff=roll, peak_ratio=pwn.max(-1), max_freq=f[pw.argmax(-1)], lowhigh=lo / np.clip(1.0 - lo, EPS, None))

def autocorr_peak(x, fs):
    """Autocorrelation features, show rhytm"""
    B, N = x.shape
    d = _demean(x)
    n2 = 1 << int(np.ceil(np.log2(2 * N)))
    F = rfft(d, n=n2, axis=-1)
    ac = np.fft.irfft(F * np.conj(F), n=n2, axis=-1)[:, :N]
    ac = ac / np.clip(ac[:, :1], EPS, None)
    dif = np.diff(ac, axis=-1)
    trough = (dif[:, :-1] < 0) & (dif[:, 1:] > 0)
    first = np.argmax(trough, axis=-1)
    has = trough.any(-1)
    idx = np.arange(N)[None, :]
    mask = idx > (first + 1)[:, None]
    acm = np.where(mask, ac, -np.inf)
    pk = acm.argmax(-1)
    h = np.where(has, ac[np.arange(B), pk], 0.0)
    return (h.astype(np.float32), np.where(has, pk / fs, 0.0).astype(np.float32))

def perm_entropy(x, order=3, delay=1):
    """Calculates the complexity of the signal"""
    B, N = x.shape
    L = N - delay * (order - 1)
    if L < 2:
        return np.full(B, np.nan, np.float32)
    emb = np.stack([x[:, i * delay:i * delay + L] for i in range(order)], -1)
    o = np.argsort(emb, axis=-1, kind='stable')
    w = (order ** np.arange(order)).astype(np.int64)
    code = (o * w).sum(-1)
    nfac = int(_fact(order))
    hi = int(w.sum() * (order - 1)) + 1
    cnt = np.stack([np.bincount(c, minlength=hi) for c in code]).astype(np.float32)
    p = cnt / np.clip(cnt.sum(-1, keepdims=True), EPS, None)
    return (-np.where(p > 0, p * np.log(p + EPS), 0.0).sum(-1) / np.log(nfac)).astype(np.float32)

def higuchi(x, kmax=8):
    """Higuchi fractal dimension"""
    B, N = x.shape
    lk, xk = ([], [])
    for k in range(1, kmax + 1):
        acc = np.zeros(B, np.float64)
        cnt = 0
        for m in range(k):
            idx = np.arange(m, N, k)
            if len(idx) < 2:
                continue
            L = np.abs(np.diff(x[:, idx], axis=-1)).sum(-1) * (N - 1) / ((len(idx) - 1) * k) / k
            acc += L
            cnt += 1
        if cnt:
            lk.append(np.log(np.clip(acc / cnt, EPS, None)))
            xk.append(np.log(1.0 / k))
    if len(lk) < 2:
        return np.full(B, np.nan, np.float32)
    Y = np.stack(lk, -1)
    Xv = np.asarray(xk)
    Xc = Xv - Xv.mean()
    return ((Y - Y.mean(-1, keepdims=True)) * Xc).sum(-1) / (Xc ** 2).sum()

def sparc(speed, fs, fc=10.0, amp_th=0.05):
    """Movement smootheness based on SPARC"""
    B, N = speed.shape
    nfft = 1 << int(np.ceil(np.log2(max(N, 8))) + 2)
    M = np.abs(rfft(speed, n=nfft, axis=-1))
    f = np.arange(M.shape[-1]) * (fs / nfft)
    M = M / np.clip(M.max(-1, keepdims=True), EPS, None)
    ok = (f <= fc)[None, :] & (M >= amp_th)
    if not ok.any():
        return np.full(B, np.nan, np.float32)
    last = M.shape[-1] - 1 - np.argmax(ok[:, ::-1], axis=-1)
    first = np.argmax(ok, axis=-1)
    idx = np.arange(M.shape[-1])[None, :]
    sel = (idx >= first[:, None]) & (idx <= last[:, None])
    span = np.clip(f[last] - f[first], EPS, None)
    df = np.diff(f)[None, :] / span[:, None]
    dM = np.diff(M, axis=-1)
    step = np.sqrt(df ** 2 + dM ** 2) * (sel[:, 1:] & sel[:, :-1])
    return (-step.sum(-1)).astype(np.float32)

def ldlj(speed, fs):
    """Log dimensionless jerk, shows smoothness"""
    dt = 1.0 / fs
    v = np.clip(np.abs(speed).max(-1), EPS, None)
    T = speed.shape[-1] * dt
    j = np.gradient(np.gradient(speed, dt, axis=-1), dt, axis=-1)
    d = T ** 3 / v ** 2 * _trapezoid(j ** 2, dx=dt, axis=-1)
    return np.where(d > 0, -np.log(np.clip(d, EPS, None)), np.nan).astype(np.float32)

def heading(acc, mag):
    """Magnetic heading if the norm of MAG in the room is satified"""
    a = acc.mean(1)
    phi = np.arctan2(a[:, 1], a[:, 2])
    th = np.arctan2(-a[:, 0], np.hypot(a[:, 1], a[:, 2]))
    cp, sp, ct, st = (np.cos(phi)[:, None], np.sin(phi)[:, None], np.cos(th)[:, None], np.sin(th)[:, None])
    mx, my, mz = (mag[..., 0], mag[..., 1], mag[..., 2])
    xh = mx * ct + my * st * sp + mz * st * cp
    yh = my * cp - mz * sp
    psi = np.arctan2(yh, xh)
    r = np.clip(np.hypot(np.cos(psi).mean(-1), np.sin(psi).mean(-1)), EPS, 1.0)
    up = np.unwrap(psi, axis=-1)
    return (np.sqrt(-2 * np.log(r)).astype(np.float32), (up[:, -1] - up[:, 0]).astype(np.float32))

def coherence(a, b, fs, band=(0.5, 5.0), nseg=4):
    """Coherence between two signals in given band"""
    B, N = a.shape
    L = max(N // nseg, 8)
    if N < 2 * L:
        return np.full(B, np.nan, np.float32)
    k = N // L
    w = np.hanning(L)[None, None, :]
    A = rfft(_demean(a[:, :k * L].reshape(B, k, L)) * w, axis=-1)
    Bx = rfft(_demean(b[:, :k * L].reshape(B, k, L)) * w, axis=-1)
    Paa = (np.abs(A) ** 2).mean(1)
    Pbb = (np.abs(Bx) ** 2).mean(1)
    Pab = (A * np.conj(Bx)).mean(1)
    C = np.abs(Pab) ** 2 / np.clip(Paa * Pbb, EPS, None)
    f = np.arange(C.shape[-1]) * (fs / L)
    m = (f >= band[0]) & (f <= band[1])
    return (C[:, m].mean(-1) if m.any() else np.full(B, np.nan)).astype(np.float32)

def symmetry(a, b):
    """Correlation between two signals after subtracing the window mean"""
    da, db = (_demean(a), _demean(b))
    d = da.std(-1) * db.std(-1)
    return np.where(d > EPS, (da * db).mean(-1) / np.clip(d, EPS, None), np.nan)

def xcorr_max(a, b):
    """Maximum cross correlation between signals a and b at any lag"""
    za = _demean(a) / np.clip(a.std(-1, keepdims=True), EPS, None)
    zb = _demean(b) / np.clip(b.std(-1, keepdims=True), EPS, None)
    n = a.shape[-1]
    n2 = 1 << int(np.ceil(np.log2(2 * n)))
    F = rfft(za, n=n2, axis=-1) * np.conj(rfft(zb, n=n2, axis=-1))
    c = np.fft.irfft(F, n=n2, axis=-1) / n
    return np.abs(c).max(-1).astype(np.float32)

def axis_idx(cols, sensor, placement):
    out = []
    for ax in 'XYZ':
        want = f'{sensor}_{ax}_{placement}'
        if want not in cols:
            return None
        out.append(cols[want])
    return np.array(out, np.int64)

def column_groups(names):
    idx = {c: i for i, c in enumerate(names)}
    within, cross = ({}, {})
    for p in PLACEMENTS:
        for pre in ('Acc', 'AC_Acc', 'DC_Acc', 'Gyr', 'Mag'):
            sensor = pre.split('_')[-1]
            cols = [f'{pre}_{ax}_{p}' if pre.startswith(('AC', 'DC')) else f'{sensor}_{ax}_{p}' for ax in 'XYZ']
            if all((c in idx for c in cols)):
                within[f'{pre}_{p}'] = np.array([idx[c] for c in cols], np.int64)
    for pre in ('Acc', 'AC_Acc', 'DC_Acc', 'Gyr', 'Mag'):
        for ax in 'XYZ':
            sensor = pre.split('_')[-1]
            cols = [f'{pre}_{ax}_{p}' if pre.startswith(('AC', 'DC')) else f'{sensor}_{ax}_{p}' for p in PLACEMENTS]
            got = [idx[c] for c in cols if c in idx]
            if len(got) > 1:
                cross[f'{pre}_{ax}'] = np.array(got, np.int64)
    for base in ('Acc_module', 'AC_Acc_module', 'DC_Acc_module', 'roll', 'pitch'):
        got = [idx[f'{base}_{p}'] for p in PLACEMENTS if f'{base}_{p}' in idx]
        if len(got) > 1:
            cross[base] = np.array(got, np.int64)
    return (within, cross)

def window_bounds(times, win, stride, n_use):
    t0, t1 = (times[0], times[-1])
    n = int(np.floor((t1 - t0 - win) / stride)) + 1
    if n <= 0:
        return (None, None)
    ws = t0 + np.arange(n) * stride
    s = np.searchsorted(times, ws, 'left')
    e = np.searchsorted(times, ws + win, 'right') - 1
    ok = (e - s + 1 >= n_use) & (s + n_use <= len(times))
    return (s[ok], e[ok])

def soft_labels(pos_codes, s, n_use, k):
    """Returns what fraction of each class is inside each window"""
    T = len(pos_codes)
    oh = np.zeros((T + 1, k), np.int32)
    oh[1:] = np.eye(k, dtype=np.int32)[pos_codes].cumsum(0)
    return (oh[s + n_use] - oh[s]).astype(np.float32) / n_use

def extract_one(args):
    """Calculate features for one recording at one scale"""
    path, scale, cfg, classes = args
    win, stride = cfg.scales[scale]
    n_nom = cfg.nominal(scale)
    n_use = int(round(cfg.min_frac * n_nom))
    df = pd.read_parquet(path)
    rec = str(df['rec'].iloc[0])
    times = df['times [s]'].to_numpy(np.float64)
    s, e = window_bounds(times, win, stride, n_use)
    if s is None or not len(s):
        return f'{rec}/{scale}: no windows'
    meta_cols = {'baby', 'timepoint', 'task', 'rec', 'position', 'times [s]'}
    fcols = [c for c in df.columns if c not in meta_cols and pd.api.types.is_numeric_dtype(df[c])]
    arr = np.ascontiguousarray(df[fcols].to_numpy(np.float32))
    name_i = {c: i for i, c in enumerate(fcols)}
    within, cross = column_groups(name_i)
    cidx = {c: i for i, c in enumerate(classes)}
    codes = np.array([cidx.get(v, cidx[NULL]) for v in map_labels(df['position'], cfg)], np.int32)
    S = soft_labels(codes, s, n_use, len(classes))
    dom = S.argmax(1)
    ratio = S.max(1)
    W = len(s)
    feat, order = ({}, [])

    def put(name, vals, sl):
        if name not in feat:
            feat[name] = np.full(W, np.nan, np.float32)
            order.append(name)
        feat[name][sl] = vals
    ai = {p: axis_idx(name_i, 'Acc', p) for p in PLACEMENTS}
    gi = {p: axis_idx(name_i, 'Gyr', p) for p in PLACEMENTS}
    mi = {p: axis_idx(name_i, 'Mag', p) for p in PLACEMENTS}
    for lo in range(0, W, cfg.win_chunk):
        hi = min(lo + cfg.win_chunk, W)
        sl = slice(lo, hi)
        off = s[lo:hi][:, None] + np.arange(n_use)[None, :]
        blk = arr[off]
        b = blk.shape[0]
        m, sd, sk, ku = moments(blk.transpose(0, 2, 1))
        for j, c in enumerate(fcols):
            put(f'MEAN_{c}', m[:, j], sl)
            put(f'SD_{c}', sd[:, j], sl)
            put(f'SKEW_{c}', sk[:, j], sl)
            put(f'KURT_{c}', ku[:, j], sl)
        q = np.quantile(blk, (0.0, 0.25, 0.5, 0.75, 1.0), axis=1)
        for qi, tag in enumerate(('MIN', 'P25', 'MED', 'P75', 'MAX')):
            for j, c in enumerate(fcols):
                put(f'{tag}_{c}', q[qi, :, j], sl)
        sp = spectra(blk.transpose(0, 2, 1).reshape(-1, n_use), FS)
        for key, v in sp.items():
            V = v.reshape(b, len(fcols))
            for j, c in enumerate(fcols):
                put(f'{c}_{key}', V[:, j], sl)
        absm = np.abs(blk).mean(1)
        for gname, ii in list(within.items()) + list(cross.items()):
            put(f'{gname}_SUM', m[:, ii].sum(1) * n_use, sl)
            put(f'{gname}_MAG', absm[:, ii].mean(1), sl)
            for x, y in combinations(range(len(ii)), 2):
                put(f'DIFF_{gname}_{x}{y}', m[:, ii[x]] - m[:, ii[y]], sl)
                put(f'ABSDIFF_{gname}_{x}{y}', absm[:, ii[x]] - absm[:, ii[y]], sl)
            if len(ii) > 1:
                Z = blk[:, :, ii]
                Zc = Z - Z.mean(1, keepdims=True)
                sdz = np.clip(Z.std(1), EPS, None)
                Az = np.abs(Z)
                Ac = Az - Az.mean(1, keepdims=True)
                sda = np.clip(Az.std(1), EPS, None)
                for x, y in combinations(range(len(ii)), 2):
                    put(f'CORR_{gname}_{x}{y}', (Zc[:, :, x] * Zc[:, :, y]).mean(1) / (sdz[:, x] * sdz[:, y]), sl)
                    put(f'ABSCORR_{gname}_{x}{y}', (Ac[:, :, x] * Ac[:, :, y]).mean(1) / (sda[:, x] * sda[:, y]), sl)
        for p in PLACEMENTS:
            c = CODE[p]
            g = blk[:, :, gi[p]] if gi[p] is not None else None
            a = blk[:, :, ai[p]] if ai[p] is not None else None
            mg = blk[:, :, mi[p]] if mi[p] is not None else None
            if g is not None:
                gm = _mag(g)
                put(f'NF_gyro_sparc_{c}', sparc(gm, FS), sl)
                put(f'NF_gyro_ldlj_{c}', ldlj(gm, FS), sl)
                put(f'NF_gyro_perment_{c}', perm_entropy(gm), sl)
                put(f'NF_gyro_netrot_{c}', np.ptp(np.cumsum(g, 1) / FS, axis=1).max(-1), sl)
            if a is not None:
                am = _mag(a)
                put(f'NF_acc_perment_{c}', perm_entropy(am), sl)
                put(f'NF_acc_higuchi_{c}', higuchi(am), sl)
                h, lag = autocorr_peak(am, FS)
                put(f'NF_acc_autocorrH_{c}', h, sl)
                put(f'NF_acc_autocorrLag_{c}', lag, sl)
            if g is not None and a is not None:
                er = (g ** 2).sum(-1).mean(-1)
                et = ((a - a.mean(1, keepdims=True)) ** 2).sum(-1).mean(-1)
                put(f'NF_rot_trans_{c}', np.log1p(er) - np.log1p(et), sl)
                put(f'NF_acc_gyro_xcorr_{c}', xcorr_max(_mag(a), _mag(g)), sl)
            if a is not None and mg is not None:
                cs, dl = heading(a, mg)
                put(f'NF_mag_head_circstd_{c}', cs, sl)
                put(f'NF_mag_head_delta_{c}', dl, sl)
        for p1, p2 in BILATERAL:
            if ai[p1] is None or ai[p2] is None:
                continue
            a1, a2 = (_mag(blk[:, :, ai[p1]]), _mag(blk[:, :, ai[p2]]))
            tag = f'{CODE[p1]}_{CODE[p2]}'
            put(f'NF_coh_{tag}', coherence(a1, a2, FS), sl)
            put(f'NF_sym_{tag}', symmetry(a1, a2), sl)
    out = pd.DataFrame({k: feat[k] for k in order})
    out.insert(0, 'baby', df['baby'].iloc[0])
    out.insert(1, 'timepoint', df['timepoint'].iloc[0])
    out.insert(2, 'task', df['task'].iloc[0])
    out.insert(3, 'rec', rec)
    out['start'] = times[s].astype(np.float32)
    out['end'] = times[s + n_use - 1].astype(np.float32)
    out['n_samp'] = np.int16(n_use)
    out['position'] = np.asarray(classes, object)[dom]
    out['ratio'] = ratio
    for j, c in enumerate(classes):
        out[f'SOFT_{c}'] = S[:, j]
    os.makedirs(os.path.join(cfg.feat_dir, scale), exist_ok=True)
    out.to_parquet(os.path.join(cfg.feat_dir, scale, f'{rec}.parquet'), compression='zstd', index=False)
    return f'{rec}/{scale}: {W} windows, {len(order)} features'

def run(cfg: Cfg, classes):
    files = sorted((os.path.join(cfg.proc_dir, f) for f in os.listdir(cfg.proc_dir) if f.endswith('.parquet')))
    jobs = [(f, s, cfg, classes) for s in cfg.scales for f in files]
    if cfg.workers == 1:
        for j in jobs:
            print(extract_one(j))
    else:
        with ProcessPoolExecutor(cfg.workers) as ex:
            for r in ex.map(extract_one, jobs, chunksize=1):
                print(r)
