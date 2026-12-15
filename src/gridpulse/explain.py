"""SHAP explanations for the LightGBM forecaster.

Global: mean |SHAP| per feature (which inputs drive the forecast).
Local: per-meter attribution, so an analyst can see *why* a meter's forecast is high.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def shap_values(model, X: pd.DataFrame, max_rows=20000, seed=0):
    import shap  # optional dependency, imported lazily

    if len(X) > max_rows:
        X = X.sample(max_rows, random_state=seed)
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)
    return X, np.asarray(sv)


def global_importance(model, X: pd.DataFrame, **kw) -> pd.DataFrame:
    Xs, sv = shap_values(model, X, **kw)
    imp = pd.DataFrame({"feature": Xs.columns, "mean_abs_shap": np.abs(sv).mean(0)})
    return imp.sort_values("mean_abs_shap", ascending=False, ignore_index=True)


def local_explanation(model, row: pd.DataFrame, top=8) -> pd.DataFrame:
    _, sv = shap_values(model, row, max_rows=len(row))
    s = pd.Series(sv[0], index=row.columns)
    s = s.reindex(s.abs().sort_values(ascending=False).index)[:top]
    return s.rename("shap").reset_index().rename(columns={"index": "feature"})
