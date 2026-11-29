"""Probe training (S7.3 difficulty, S8.3 settled): standardise + L2 logistic regression, choose layer/C by dev AUROC.
Weights are folded back to raw features so runtime uses sigmoid(w.h + b) with no scaler."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def fit_probe(Xf, yf, Xd, yd, C: float = 1.0) -> dict:
    sc = StandardScaler().fit(Xf)
    clf = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(Xf), yf)
    auc = roc_auc_score(yd, clf.predict_proba(sc.transform(Xd))[:, 1])
    w = clf.coef_[0] / sc.scale_
    b = float(clf.intercept_[0] - (w * sc.mean_).sum())
    return {"w": w.astype(np.float32), "b": b, "auroc": float(auc), "C": C}


def best_probe(feats: dict, yf, yd, Cs=(0.001, 0.01, 0.1, 1.0)) -> tuple[int, dict]:
    """feats: layer -> (X_fit, X_dev). Returns (layer, probe) with the best dev AUROC."""
    best = None
    for layer, (Xf, Xd) in feats.items():
        for C in Cs:
            p = fit_probe(Xf, yf, Xd, yd, C)
            if best is None or p["auroc"] > best[1]["auroc"]:
                best = (layer, p)
    return best


def p_hard(h, probe) -> float:
    return float(sigmoid(np.dot(probe["w"], h) + probe["b"]))


def gamma_for(p_hard_value: float, gamma_min: float, gamma_max: float) -> float:
    """Easy question -> strong compression; hard -> light (Component D)."""
    return gamma_min + (gamma_max - gamma_min) * (1.0 - p_hard_value)
