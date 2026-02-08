# paper/src/mv_utils.py
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F

EPS = 1e-12


def js_divergence_matrix(P: np.ndarray) -> np.ndarray:
    """
    Jensen-Shannon divergence for simplex rows.
    P: (N,K), each row sums to 1.
    Returns: (N,N) matrix.
    """
    P = np.clip(P, EPS, 1.0)
    P = P / np.sum(P, axis=1, keepdims=True)
    logP = np.log(P)

    N = P.shape[0]
    D = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        Pi = P[i:i+1]  # (1,K)
        Mi = 0.5 * (Pi + P)  # (N,K)
        logMi = np.log(np.clip(Mi, EPS, 1.0))
        # KL(Pi||Mi): sum Pi * (logPi - logMi)
        kl1 = np.sum(Pi * (logP[i:i+1] - logMi), axis=1)
        # KL(P||Mi): sum P * (logP - logMi)
        kl2 = np.sum(P * (logP - logMi), axis=1)
        D[i] = 0.5 * (kl1 + kl2)
    # symmetric by construction
    return D

def cosine_distance_matrix(X: np.ndarray) -> np.ndarray:
    X = X.astype(np.float32)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = X / np.maximum(n, EPS)
    S = Xn @ Xn.T
    S = np.clip(S, -1.0, 1.0)
    return (1.0 - S).astype(np.float32)

def wasserstein_distance_matrix_gaussian(mus: np.ndarray, sigmas: np.ndarray) -> np.ndarray:
    """
    Computes pairwise 2-Wasserstein distance between Gaussians N(mu_i, Sigma_i).
    W2^2 = ||m1-m2||^2 + Tr(S1 + S2 - 2(S1^0.5 S2 S1^0.5)^0.5)
    mus: (N, M)
    sigmas: (N, M, M)
    """
    # Prefer scipy for sqrtm if available, else numpy eigh
    from scipy.linalg import sqrtm
    
    N = mus.shape[0]
    D_mat = np.zeros((N, N), dtype=np.float32)
    
    # Precompute sqrt of sigmas to save time?
    # S_sqrt[i] = Sigma_i^{1/2}
    # Using eigh for stability since covariance is symmetric positive definite
    S_sqrt = []
    for i in range(N):
        vals, vecs = np.linalg.eigh(sigmas[i])
        vals = np.maximum(vals, 0.0)
        sq = vecs @ np.diag(np.sqrt(vals)) @ vecs.T
        S_sqrt.append(sq)
        
    for i in range(N):
        for j in range(i + 1, N):

            diff = mus[i] - mus[j]
            term1 = np.sum(diff**2)

            A = S_sqrt[i] @ sigmas[j] @ S_sqrt[i]

            A = 0.5 * (A + A.T)
            vals_A = np.linalg.eigvalsh(A) # fast for symmetric
            vals_A = np.maximum(vals_A, 0.0)
            tr_sqrt_A = np.sum(np.sqrt(vals_A))
            
            tr_S1 = np.trace(sigmas[i])
            tr_S2 = np.trace(sigmas[j])
            
            term2 = tr_S1 + tr_S2 - 2.0 * tr_sqrt_A
            
            w2_sq = term1 + term2
            dist = np.sqrt(np.maximum(w2_sq, 0.0))
            D_mat[i, j] = dist
            D_mat[j, i] = dist
            
    return D_mat.astype(np.float32)



def edge_prob_from_distance_and_reliability(
    D: np.ndarray,              # (N,N)
    r: np.ndarray,              # (N,)
    a: float = 2.0,
    b: float = 8.0,
    c: float = 1.0,
) -> np.ndarray:
    """
    Pi_ij = sigmoid(a - b*D_ij + c*log(r_i*r_j))
    """
    N = D.shape[0]
    rr = np.clip(r, 1e-6, 1.0)
    log_rr = np.log(rr + 1e-12)
    L = log_rr.reshape(N, 1) + log_rr.reshape(1, N)
    logits = a - b * D + c * L
    Pi = 1.0 / (1.0 + np.exp(-logits))
    np.fill_diagonal(Pi, 1.0)
    return Pi.astype(np.float32)

def topk_sparsify(Pi: np.ndarray, k: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """
    Keep top-k outgoing edges per node by Pi.
    Returns edges (2,E) and weights (E,)
    """
    N = Pi.shape[0]
    edges = []
    weights = []
    for i in range(N):
        idx = np.argsort(-Pi[i])  # descending
        idx = idx[idx != i]
        nbrs = idx[:k]
        for j in nbrs:
            edges.append((i, j))
            weights.append(float(Pi[i, j]))
    edges = np.array(edges, dtype=np.int64).T
    weights = np.array(weights, dtype=np.float32)
    return edges, weights

def build_dense_adj(N: int, edges: np.ndarray, weights: np.ndarray, self_loop_weight: float = 1.0) -> torch.Tensor:
    A = torch.zeros((N, N), dtype=torch.float32)
    E = edges.shape[1]
    for e in range(E):
        i = int(edges[0, e]); j = int(edges[1, e])
        w = float(weights[e])
        A[i, j] = torch.maximum(A[i, j], torch.tensor(w))
        A[j, i] = torch.maximum(A[j, i], torch.tensor(w))  # undirected
    for i in range(N):
        A[i, i] = max(float(A[i, i].item()), self_loop_weight)
    # Normalize
    d = torch.sum(A, dim=1, keepdim=True)
    d_inv_sqrt = 1.0 / torch.sqrt(torch.clamp(d, min=1e-12))
    A_norm = d_inv_sqrt * A * d_inv_sqrt.T
    return A_norm


def sparsemax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    Sparsemax: Martins & Astudillo (2016).
    logits: (..., K)
    """
    z = logits
    z = z - z.max(dim=dim, keepdim=True).values
    zs = torch.sort(z, dim=dim, descending=True).values
    k = torch.arange(1, zs.size(dim) + 1, device=z.device, dtype=z.dtype)
    # Compute k * z_k > (sum_{j<=k} z_j - 1)
    cssv = torch.cumsum(zs, dim=dim) - 1
    # broadcast k
    view = [1] * z.dim()
    view[dim] = -1
    k_view = k.view(view)
    cond = zs * k_view > cssv
    # Find k_z = max k satisfying cond
    k_z = cond.sum(dim=dim, keepdim=True).clamp(min=1)
    # tau = (sum_{j<=k_z} z_j - 1) / k_z
    tau = (cssv.gather(dim, k_z - 1)) / k_z
    p = torch.clamp(z - tau, min=0)
    return p

def hsic_gaussian(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """
    HSIC with Gaussian kernel, biased estimator.
    X: (N,Dx), Y: (N,Dy)
    """
    N = X.shape[0]
    # median heuristic for sigma
    def _rbf(A):
        dist2 = torch.cdist(A, A).pow(2)
        # median
        med = torch.median(dist2.detach())
        sigma2 = torch.clamp(med, min=1e-6)
        K = torch.exp(-dist2 / (2.0 * sigma2))
        return K

    K = _rbf(X)
    L = _rbf(Y)
    H = torch.eye(N, device=X.device) - (1.0 / N) * torch.ones((N, N), device=X.device)
    KH = K @ H
    LH = L @ H
    hsic = torch.trace(KH @ LH) / ((N - 1) ** 2 + 1e-12)
    return hsic


def vicreg_loss(z1: torch.Tensor, z2: torch.Tensor, sim_w=25.0, var_w=25.0, cov_w=1.0) -> torch.Tensor:
    """
    VICReg: invariance + variance + covariance.
    z1,z2: (N,D)
    """
    N, D = z1.shape
    # invariance
    sim = F.mse_loss(z1, z2)

    # variance
    std_z1 = torch.sqrt(z1.var(dim=0) + 1e-4)
    std_z2 = torch.sqrt(z2.var(dim=0) + 1e-4)
    var = torch.mean(F.relu(1.0 - std_z1)) + torch.mean(F.relu(1.0 - std_z2))

    # covariance
    z1c = z1 - z1.mean(dim=0)
    z2c = z2 - z2.mean(dim=0)
    cov_z1 = (z1c.T @ z1c) / (N - 1 + 1e-12)
    cov_z2 = (z2c.T @ z2c) / (N - 1 + 1e-12)
    off = lambda M: M.flatten()[:-1].view(D - 1, D + 1)[:, 1:].flatten()
    cov = (off(cov_z1).pow(2).sum() / D) + (off(cov_z2).pow(2).sum() / D)

    return sim_w * sim + var_w * var + cov_w * cov


def sinkhorn_barycenter_1d(
    mus: list[torch.Tensor],      # list of (N,D) simplex dists
    weights: torch.Tensor,        # (N,V) barycenter weights per item
    eps: float = 0.05,
    iters: int = 30,
) -> torch.Tensor:
    """
    Compute per-item barycenter for 1D bin distributions using Sinkhorn iterations.
    mus[v]: (N,D), D=256 bins (or any D).
    weights: (N,V), sum to 1 per row.
    Returns: bar (N,D)
    """
    device = mus[0].device
    N, D = mus[0].shape
    V = len(mus)

    # 1D cost C_{ab}=|a-b| (scaled)
    idx = torch.arange(D, device=device, dtype=torch.float32)
    C = torch.abs(idx.view(-1, 1) - idx.view(1, -1)) / max(D - 1, 1)
    K = torch.exp(-C / max(eps, 1e-6))  # (D,D)

    # Initialize barycenter as uniform
    bar = torch.full((N, D), 1.0 / D, device=device)

    # For each view keep scaling vectors
    u = [torch.ones((N, D), device=device) for _ in range(V)]
    v = [torch.ones((N, D), device=device) for _ in range(V)]

    for _ in range(iters):
        # Update u,v for each view given current bar
        for t in range(V):
            # K @ v_t^T -> (D,D)*(N,D)^T not directly; use batch matmul via einsum
            Kv = torch.einsum("ab,nb->na", K, v[t])  # (N,D)
            u[t] = mus[t] / torch.clamp(Kv, min=1e-12)

            KTu = torch.einsum("ab,nb->na", K.T, u[t])
            v[t] = bar / torch.clamp(KTu, min=1e-12)

        # Update bar via weighted geometric mean of K^T u
        logs = []
        for t in range(V):
            KTu = torch.einsum("ab,nb->na", K.T, u[t])
            logs.append(torch.log(torch.clamp(KTu, min=1e-12)))
        stacked = torch.stack(logs, dim=2)  # (N,D,V)
        w = weights.unsqueeze(1)            # (N,1,V)
        bar = torch.exp(torch.sum(w * stacked, dim=2))  # (N,D)
        bar = bar / torch.clamp(bar.sum(dim=1, keepdim=True), min=1e-12)

    return bar
