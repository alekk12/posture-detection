from __future__ import annotations
import numpy as np

def floor_array(classes, floors, default):
    """Sets how pure each window has to be"""
    return np.array([floors.get(str(c), default) for c in classes], np.float32)

def purity(ratio, y, floor_by_class, min_w):
    """Calculate purity ased on purity ratio and floor"""
    f = floor_by_class[y]
    r = np.asarray(ratio, np.float32)
    w = np.clip((r - f) / np.clip(1.0 - f, 1e-6, None), 0.0, 1.0)
    return w, w >= min_w

def class_weights(y, w, k, alpha):
    """Calculates weights per class"""
    mass = np.bincount(y, weights=w, minlength=k).astype(np.float64)
    out = np.zeros(k)
    have = mass > 0
    if not have.any():
        return out
    out[have] = (mass[have].mean() / mass[have]) ** alpha
    return out

def sample_weights(y, ratio, floor_by_class, k, min_w, alpha, rows):
    """class weights from training data"""
    w, ok = purity(ratio, y, floor_by_class, min_w)
    fit = np.zeros(len(y), bool)
    fit[rows] = True
    fit &= ok
    cw = class_weights(y[fit], w[fit], k, alpha)
    return (w * cw[y]).astype(np.float32)