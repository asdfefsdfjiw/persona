# paper/src/preprocess.py
from __future__ import annotations
import numpy as np
from sklearn.covariance import LedoitWolf

EPS = 1e-12

def l2norm(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, EPS)

def robust_z(X: np.ndarray) -> np.ndarray:
    med = np.median(X, axis=0, keepdims=True)
    q1 = np.quantile(X, 0.25, axis=0, keepdims=True)
    q3 = np.quantile(X, 0.75, axis=0, keepdims=True)
    iqr = np.maximum(q3 - q1, EPS)
    return (X - med) / iqr

def whiten_shrinkage(X: np.ndarray) -> np.ndarray:
    """
    Small-sample stable whitening using LedoitWolf shrinkage covariance.
    Returns: X_whitened (zero-mean, covariance ~ I).
    """
    Xc = X - np.mean(X, axis=0, keepdims=True)
    lw = LedoitWolf().fit(Xc)
    cov = lw.covariance_.astype(np.float64)
    # eigen-decompose
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 1e-10)
    W = (vecs / np.sqrt(vals)) @ vecs.T  # cov^{-1/2}
    Xw = (Xc @ W).astype(np.float32)
    return Xw

def smooth_simplex(p: np.ndarray, alpha: float = 1e-3) -> np.ndarray:
    """Additive smoothing then renormalize."""
    p = np.maximum(p, 0.0)
    p = p + alpha
    p = p / np.maximum(np.sum(p, axis=1, keepdims=True), EPS)
    return p

def shrink_to_uniform(p: np.ndarray, lam: float) -> np.ndarray:
    """Shrink composition toward uniform distribution."""
    K = p.shape[1]
    u = np.full((p.shape[0], K), 1.0 / K, dtype=np.float32)
    return (1.0 - lam) * p + lam * u

def clr_transform(p: np.ndarray) -> np.ndarray:
    """Centered log-ratio transform: log(p) - mean(log(p))."""
    p = np.maximum(p, EPS)
    logp = np.log(p)
    meanlog = np.mean(logp, axis=1, keepdims=True)
    return (logp - meanlog).astype(np.float32)

def logit_transform(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    x = np.clip(x, eps, 1.0 - eps)
    return np.log(x / (1.0 - x)).astype(np.float32)

def log1p_transform(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.maximum(x, 0.0)).astype(np.float32)

def preprocess_simplex_view(
    p: np.ndarray,
    shrink_lam: float = 0.02,
    do_whiten: bool = True,
) -> np.ndarray:
    p = smooth_simplex(p, alpha=1e-3)
    p = shrink_to_uniform(p, lam=shrink_lam)
    X = clr_transform(p)
    X = robust_z(X)
    if do_whiten and X.shape[1] > 1:
        X = whiten_shrinkage(X)
    return l2norm(X)

def preprocess_ratio_view(
    x: np.ndarray,
    do_whiten: bool = True,
) -> np.ndarray:
    X = logit_transform(x)
    X = robust_z(X)
    if do_whiten and X.shape[1] > 1:
        X = whiten_shrinkage(X)
    return l2norm(X)

def preprocess_pos_scalar_view(
    x: np.ndarray,
    do_whiten: bool = False,  # often unnecessary for 1-3 dims
) -> np.ndarray:
    X = log1p_transform(x)
    X = robust_z(X)
    if do_whiten and X.shape[1] > 1:
        X = whiten_shrinkage(X)
    return l2norm(X)
