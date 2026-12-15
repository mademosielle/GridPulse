import numpy as np


def wape(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    return float(np.abs(y - p).sum() / max(np.abs(y).sum(), 1e-9))


def report(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    return {
        "WAPE": round(wape(y, p), 4),
        "MAE": round(float(np.abs(y - p).mean()), 5),
        "RMSE": round(float(np.sqrt(((y - p) ** 2).mean())), 5),
        "rows": int(len(y)),
    }
