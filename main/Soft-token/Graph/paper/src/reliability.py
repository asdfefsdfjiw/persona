# paper/src/reliability.py
from __future__ import annotations
import numpy as np

EPS = 1e-12

def bernstein_bound(u: np.ndarray, n: np.ndarray, delta: float = 0.05) -> np.ndarray:
    """
    Bernstein-style proxy bound:
      b = sqrt(2*u*ln(1/d)/n) + 3*ln(1/d)/n
    u: uncertainty proxy (>=0), shape (N,)
    n: sample size per item, shape (N,)
    """
    n = np.maximum(n, 1.0)
    ln = np.log(1.0 / np.maximum(delta, 1e-12))
    return np.sqrt(2.0 * u * ln / n) + 3.0 * ln / n

def reliability_from_bound(b: np.ndarray, tau: float = 1.0) -> np.ndarray:
    """r = exp(-b/tau) in (0,1]."""
    return np.exp(-b / max(tau, 1e-6)).astype(np.float32)

def uncertainty_proxy_simplex(p: np.ndarray) -> np.ndarray:
    """
    Proxy uncertainty for a simplex distribution p (N,K).
    Use sum_k p_k (1 - p_k) which is maximized for uniform, minimized for one-hot.
    """
    p = np.clip(p, 0.0, 1.0)
    return np.sum(p * (1.0 - p), axis=1).astype(np.float32)

def uncertainty_proxy_ratio(x: np.ndarray) -> np.ndarray:
    """
    Proxy uncertainty for ratios in [0,1]. For multi-d ratio vector, sum of p(1-p).
    """
    x = np.clip(x, 0.0, 1.0)
    return np.sum(x * (1.0 - x), axis=1).astype(np.float32)

def uncertainty_proxy_scalar(x: np.ndarray) -> np.ndarray:
    """
    Proxy uncertainty for positive scalars: use normalized variance proxy across dims.
    For 1-d, use 1.0 (constant) so bound scales only with sample size.
    """
    if x.ndim == 1:
        return np.ones_like(x, dtype=np.float32)
    if x.shape[1] == 1:
        return np.ones((x.shape[0],), dtype=np.float32)
    var = np.var(x, axis=1)
    return (var / (np.mean(var) + EPS)).astype(np.float32)

def compute_reliability_simplex(p: np.ndarray, n: np.ndarray, delta: float = 0.05, tau: float = 1.0) -> np.ndarray:
    u = uncertainty_proxy_simplex(p)
    b = bernstein_bound(u=u, n=n, delta=delta)
    return reliability_from_bound(b, tau=tau)

def compute_reliability_ratio(x: np.ndarray, n: np.ndarray, delta: float = 0.05, tau: float = 1.0) -> np.ndarray:
    u = uncertainty_proxy_ratio(x)
    b = bernstein_bound(u=u, n=n, delta=delta)
    return reliability_from_bound(b, tau=tau)

def compute_reliability_scalar(x: np.ndarray, n: np.ndarray, delta: float = 0.05, tau: float = 1.0) -> np.ndarray:
    u = uncertainty_proxy_scalar(x)
    b = bernstein_bound(u=u, n=n, delta=delta)
    return reliability_from_bound(b, tau=tau)
