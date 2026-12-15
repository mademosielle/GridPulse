"""Split-conformal prediction intervals for the forecast.

Calibrated on a held-out month that the point model never saw (the early-stopping
month is not used for calibration). Residuals are normalised by each meter's scale so
one quantile covers small and large consumers, and are computed per horizon bucket
because error grows with days ahead. This is the split-conformal method that MAPIE
implements; it is written out here so the coverage guarantee is easy to audit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON_BINS = [0, 7, 14, 21, 32]


def _bucket(days_ahead):
    return pd.cut(days_ahead, HORIZON_BINS, right=False, labels=False).to_numpy()


def calibrate(y, p, scale, days_ahead, alpha=0.1):
    """Return {bucket: q} where q is the conformal quantile of |y - p| / scale."""
    r = np.abs(np.asarray(y) - np.asarray(p)) / np.asarray(scale)
    b = _bucket(days_ahead)
    q = {}
    for k in np.unique(b[~np.isnan(b)]):
        rk = np.sort(r[b == k])
        n = len(rk)
        level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
        q[int(k)] = float(np.quantile(rk, level, method="higher"))
    return q


def interval(p, scale, days_ahead, q):
    b = _bucket(days_ahead)
    w = np.array([q.get(int(k), max(q.values())) for k in np.nan_to_num(b, nan=len(q) - 1)])
    w = w * np.asarray(scale)
    return np.clip(p - w, 0, None), p + w


def coverage(y, lo, hi):
    y = np.asarray(y)
    return float(((y >= lo) & (y <= hi)).mean())
