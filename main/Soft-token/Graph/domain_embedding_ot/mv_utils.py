from __future__ import annotations

import math
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F


def safe_log(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return torch.log(torch.clamp(x, min=eps))


def normalize_rows(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    denom = x.sum(dim=1, keepdim=True)
    denom = torch.clamp(denom, min=eps)
    return x / denom


def l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / (x.norm(p=2, dim=1, keepdim=True) + eps)


def zscore(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if x.size(0) <= 1:
        return x
    mu = x.mean(dim=0, keepdim=True)
    sd = x.std(dim=0, keepdim=True) + eps
    return (x - mu) / sd


def robust_zscore(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Median/IQR scaling per dim."""
    if x.size(0) <= 1:
        return x
    med = x.median(dim=0, keepdim=True).values
    q1 = x.quantile(0.25, dim=0, keepdim=True)
    q3 = x.quantile(0.75, dim=0, keepdim=True)
    iqr = (q3 - q1).clamp(min=eps)
    return (x - med) / iqr


def clr_transform(p: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Centered log-ratio for compositional data. p is row-stochastic."""
    p = torch.clamp(p, min=eps)
    logp = torch.log(p)
    mean_log = logp.mean(dim=1, keepdim=True)
    return logp - mean_log


def logit_transform(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    x = torch.clamp(x, min=eps, max=1 - eps)
    return torch.log(x) - torch.log(1 - x)


def js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Jensen-Shannon divergence for row vectors p,q on simplex."""
    p = torch.clamp(p, min=eps)
    q = torch.clamp(q, min=eps)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    kl_pm = (p * (torch.log(p) - torch.log(m))).sum()
    kl_qm = (q * (torch.log(q) - torch.log(m))).sum()
    return 0.5 * (kl_pm + kl_qm)


def pairwise_js(P: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Pairwise JS divergence matrix for P (N,K) on simplex."""
    N = P.size(0)
    out = torch.zeros((N, N), dtype=P.dtype, device=P.device)
    for i in range(N):
        for j in range(i + 1, N):
            d = js_divergence(P[i], P[j], eps=eps)
            out[i, j] = d
            out[j, i] = d
    return out


def pairwise_cosine_distance(X: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    Xn = l2_normalize(X, eps=eps)
    sim = Xn @ Xn.t()
    # cosine distance in [0,2]
    return (1 - sim).clamp(min=0)


# -------- Sparse attention: sparsemax / entmax(1.5) --------

def sparsemax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Sparsemax: Euclidean projection onto simplex.
    logits: (..., n)
    """
    z = logits
    z = z - z.max(dim=dim, keepdim=True).values
    # sort descending
    zs, _ = torch.sort(z, dim=dim, descending=True)
    # compute k(z)
    range = torch.arange(1, zs.size(dim) + 1, device=z.device, dtype=z.dtype)
    # reshape range to broadcast
    view = [1] * z.dim()
    view[dim] = -1
    range = range.view(view)

    cumsums = zs.cumsum(dim)
    # determine support
    bound = 1 + range * zs
    is_gt = bound > cumsums
    k = is_gt.sum(dim=dim, keepdim=True).clamp(min=1)

    # tau = (sum_{j<=k} z_j - 1)/k
    idx = k - 1
    tau = (cumsums.gather(dim, idx) - 1) / k.to(z.dtype)
    p = torch.clamp(z - tau, min=0)
    return p


def entmax15(logits: torch.Tensor, dim: int = -1, n_iter: int = 50) -> torch.Tensor:
    """A simple iterative entmax(1.5) implementation (bisection on tau).
    Not the fastest, but OK for tiny graphs (N<=200).
    """
    z = logits
    z = z - z.max(dim=dim, keepdim=True).values

    # For alpha=1.5, solution: p = [ (z - tau)_+ ]^2, normalized.
    # Need tau such that sum p = 1.
    # Bisection on tau.

    lo = z.min(dim=dim, keepdim=True).values - 1.0
    hi = z.max(dim=dim, keepdim=True).values

    for _ in range(n_iter):
        tau = (lo + hi) / 2
        p = torch.clamp(z - tau, min=0) ** 2
        s = p.sum(dim=dim, keepdim=True)
        hi = torch.where(s > 1, tau, hi)
        lo = torch.where(s <= 1, tau, lo)

    tau = (lo + hi) / 2
    p = torch.clamp(z - tau, min=0) ** 2
    p = p / (p.sum(dim=dim, keepdim=True) + 1e-12)
    return p


# -------- HSIC (RBF kernel) --------

def hsic_rbf(X: torch.Tensor, Y: torch.Tensor, sigma: Optional[float] = None) -> torch.Tensor:
    """Unbiased-ish HSIC with RBF kernels. X,Y: (N,D)
    For small N it's fine.
    """
    N = X.size(0)
    if sigma is None:
        # median heuristic on X
        with torch.no_grad():
            Dx = pairwise_cosine_distance(X)
            med = Dx[Dx > 0].median().item() if (Dx > 0).any() else 1.0
        sigma = float(max(med, 1e-3))

    def rbf(A: torch.Tensor) -> torch.Tensor:
        # squared euclidean distances
        AA = (A ** 2).sum(dim=1, keepdim=True)
        D2 = AA + AA.t() - 2 * (A @ A.t())
        K = torch.exp(-D2 / (2 * sigma ** 2))
        return K

    K = rbf(X)
    L = rbf(Y)
    H = torch.eye(N, device=X.device, dtype=X.dtype) - (1.0 / N) * torch.ones((N, N), device=X.device, dtype=X.dtype)
    KH = K @ H
    LH = L @ H
    hsic = (KH * LH).sum() / ((N - 1) ** 2 + 1e-12)
    return hsic


# -------- Entropic OT: Sinkhorn divergence (optional) --------

def sinkhorn_knopp(a: torch.Tensor, b: torch.Tensor, C: torch.Tensor, eps: float = 0.05, n_iter: int = 200) -> torch.Tensor:
    """Compute entropic OT cost between histograms a,b on simplex.
    a,b: (K,) nonnegative sum=1
    C: (K,K) cost matrix
    """
    Kmat = torch.exp(-C / eps)
    u = torch.ones_like(a)
    v = torch.ones_like(b)
    for _ in range(n_iter):
        u = a / (Kmat @ v + 1e-12)
        v = b / (Kmat.t() @ u + 1e-12)
    P = torch.diag(u) @ Kmat @ torch.diag(v)
    cost = (P * C).sum()
    return cost


def sinkhorn_divergence(a: torch.Tensor, b: torch.Tensor, C: torch.Tensor, eps: float = 0.05, n_iter: int = 200) -> torch.Tensor:
    """S_eps(a,b) = OT_eps(a,b) - 0.5 OT_eps(a,a) - 0.5 OT_eps(b,b)"""
    ab = sinkhorn_knopp(a, b, C, eps=eps, n_iter=n_iter)
    aa = sinkhorn_knopp(a, a, C, eps=eps, n_iter=n_iter)
    bb = sinkhorn_knopp(b, b, C, eps=eps, n_iter=n_iter)
    return ab - 0.5 * aa - 0.5 * bb
