# baseline/utils_preprocess.py
from __future__ import annotations
import numpy as np

EPS = 1e-12

def _robust_z(x: np.ndarray) -> np.ndarray:
    """Robust z-score: (x - median) / IQR."""
    med = np.median(x, axis=0, keepdims=True)
    q1 = np.quantile(x, 0.25, axis=0, keepdims=True)
    q3 = np.quantile(x, 0.75, axis=0, keepdims=True)
    iqr = np.maximum(q3 - q1, EPS)
    return (x - med) / iqr

def _l2norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, EPS)

def preprocess_features_baseline(
    X: np.ndarray,
    do_robust: bool = True,
    do_l2: bool = True,
) -> np.ndarray:
    """
    Simple baseline preprocessing:
    - robust z-score per dim
    - l2 normalize per row
    """
    Y = X.astype(np.float32)
    if do_robust:
        Y = _robust_z(Y)
    if do_l2:
        Y = _l2norm(Y)
    return Y
