from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from .weights import class_weights
EPS = 1e-9

def kernel(n, kind="triangular"):
    """Sets flat or triangualr weights on the window"""
    if kind == "uniform":
        return np.ones(n, np.float32)
    x = np.linspace(-1, 1, n, dtype=np.float32)
    return np.clip(1.0 - np.abs(x), 1e-3, None)

def to_grid(start, end, P, grid, kind="triangular", chunk=4096):
    K = P.shape[1]
    num = np.zeros((len(grid), K))
    den = np.zeros(len(grid))
    a = np.searchsorted(grid, start, "left")
    b = np.searchsorted(grid, end, "right")
    n = int(np.median(np.maximum(b - a, 1)))
    ker = kernel(n, kind)
    for lo in range(0, len(a), chunk):
        hi = min(lo + chunk, len(a))
        idx = a[lo:hi, None] + np.arange(n)[None, :]
        wk = ker[None, :] * (idx < len(grid))
        idx = np.clip(idx, 0, len(grid) - 1)
        np.add.at(num, idx.ravel(), (wk[:, :, None] * P[lo:hi, None, :]).reshape(-1, K))
        np.add.at(den, idx.ravel(), wk.ravel())
    Q = num / np.clip(den, EPS, None)[:, None]
    s = Q.sum(1, keepdims=True)
    return np.where(s > EPS, Q / np.clip(s, EPS, None), 1.0 / K).astype(np.float32)

def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)

def log_stack(G):
    return np.log(np.clip(G, EPS, None))

class Fusion:
    def __init__(self, w, b):
        self.w = np.asarray(w, float)
        self.b = np.asarray(b, float)
    @classmethod
    def initial(cls, k, scales, weights):
        w = np.array([weights.get(s, 1.0 / len(scales)) for s in scales], float)
        return cls(np.tile(w, (k, 1)), np.zeros(k))
    def fit(self, L, y, l2=1e-3, alpha=1.0):
        S, _, K = L.shape
        cw = class_weights(y, np.ones(len(y)), K, alpha)
        fw = cw[y] / cw[y].mean()
        x0 = np.concatenate([self.w.ravel(), self.b])
        bounds = [(0.0, None)] * (K * S) + [(None, None)] * K
        r = minimize(_nll, x0, args=(L, y, fw, K, S, l2, self.w, self.b), jac=True,
                     method="L-BFGS-B", bounds=bounds,
                     options=dict(maxiter=500, ftol=1e-10))
        return Fusion(r.x[:K * S].reshape(K, S), r.x[K * S:])
    def __call__(self, G):
        return softmax(np.einsum("stk,ks->tk", log_stack(G), self.w) + self.b)

def _nll(theta, L, y, fw, K, S, l2, w0, b0):
    w = theta[:K * S].reshape(K, S)
    b = theta[K * S:]
    p = softmax(np.einsum("stk,ks->tk", L, w) + b)
    n = len(y)
    loss = -(fw * np.log(np.clip(p[np.arange(n), y], EPS, None))).mean()
    loss += l2 * (((w - w0) ** 2).sum() + ((b - b0) ** 2).sum())
    d = p.copy()
    d[np.arange(n), y] -= 1.0
    d *= fw[:, None] / n
    gw = np.einsum("stk,tk->ks", L, d) + 2 * l2 * (w - w0)
    gb = d.sum(0) + 2 * l2 * (b - b0)
    return loss, np.concatenate([gw.ravel(), gb])

def stack_for_fit(grids, labels, max_n, seed):
    """Stack grids and labels for fitting, max_n sets subsample max size"""
    Ls, ys = [], []
    for r, G in grids.items():
        Ls.append(log_stack(G))
        ys.append(labels[r])
    if not ys:
        raise ValueError("no labelled frames to fit the fusion on")
    L = np.concatenate(Ls, axis=1)
    y = np.concatenate(ys)
    if len(y) > max_n:
        i = np.sort(np.random.default_rng(seed).choice(len(y), max_n, replace=False))
        L, y = L[:, i, :], y[i]
    return L.astype(np.float64), y.astype(int)