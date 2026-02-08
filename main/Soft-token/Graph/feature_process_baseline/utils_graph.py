# baseline/utils_graph.py
from __future__ import annotations
import numpy as np

EPS = 1e-12

def cosine_distance_matrix(X: np.ndarray) -> np.ndarray:
    """Return NxN cosine distance matrix (1 - cosine sim)."""
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), EPS)
    S = Xn @ Xn.T
    S = np.clip(S, -1.0, 1.0)
    return 1.0 - S

def build_knn_graph_from_distance(
    D: np.ndarray,
    k: int = 8,
    self_loops: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    From NxN distance matrix, return edges (2,E) and weights (E,) with weight=exp(-dist).
    """
    N = D.shape[0]
    edges = []
    weights = []
    for i in range(N):
        idx = np.argsort(D[i])  # ascending dist
        if not self_loops:
            idx = idx[idx != i]
        nbrs = idx[:k]
        for j in nbrs:
            w = float(np.exp(-D[i, j]))
            edges.append((i, j))
            weights.append(w)
    edges = np.array(edges, dtype=np.int64).T  # (2,E)
    weights = np.array(weights, dtype=np.float32)
    return edges, weights

def symmetrize_edges(edges: np.ndarray, weights: np.ndarray, N: int) -> tuple[np.ndarray, np.ndarray]:
    """Make edges undirected by adding reverse edges and combining duplicates by max weight."""
    # Build dict for max weight
    d = {}
    E = edges.shape[1]
    for e in range(E):
        i, j = int(edges[0, e]), int(edges[1, e])
        w = float(weights[e])
        d[(i, j)] = max(d.get((i, j), 0.0), w)
        d[(j, i)] = max(d.get((j, i), 0.0), w)
    # Optionally add self loops
    for i in range(N):
        d[(i, i)] = max(d.get((i, i), 0.0), 1.0)
    ed = np.array(list(d.keys()), dtype=np.int64).T
    ws = np.array([d[k] for k in d.keys()], dtype=np.float32)
    return ed, ws
