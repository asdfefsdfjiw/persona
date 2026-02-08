# paper/src/keyword_ot.py
from __future__ import annotations
import json
import numpy as np
import torch
import torch.nn.functional as F

EPS = 1e-12

def load_keywords_json(path: str) -> dict:
    """
    Expected format:
    {
      "Electronics": {"keywords": [...], "weights": [...] or null},
      ...
    }
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def embed_keywords(domains: list[str], kw_data: dict, model_name: str, topk: int = 128) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Returns:
      embs_list: list of (K, M) arrays
      w_list: list of (K,) arrays sum to 1
    """
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        raise RuntimeError("Please install sentence-transformers to use keyword view.") from e

    enc = SentenceTransformer(model_name)

    embs_list = []
    w_list = []
    for d in domains:
        item = kw_data.get(d, None)
        if item is None:
            raise ValueError(f"Domain '{d}' missing in keywords.json")
        kws = item.get("keywords", [])
        if len(kws) == 0:
            raise ValueError(f"Domain '{d}' has empty keywords")
        kws = kws[:topk]
        embs = enc.encode(kws, normalize_embeddings=True)  # (K,M)
        embs_list.append(embs.astype(np.float32))

        w = item.get("weights", None)
        if w is None:
            wv = np.ones((len(kws),), dtype=np.float32) / len(kws)
        else:
            w = np.array(w[:len(kws)], dtype=np.float32)
            w = np.maximum(w, 0.0)
            wv = w / (np.sum(w) + EPS)
        w_list.append(wv.astype(np.float32))

    return embs_list, w_list

def sinkhorn_plan(p: torch.Tensor, q: torch.Tensor, C: torch.Tensor, eps: float = 0.05, iters: int = 80) -> torch.Tensor:
    """
    Standard Sinkhorn (retained for reference or specific use cases).
    """
    Kmat = torch.exp(-C / max(eps, 1e-6))
    u = torch.ones_like(p)
    v = torch.ones_like(q)
    for _ in range(iters):
        Kv = Kmat @ v
        u = p / torch.clamp(Kv, min=1e-12)
        KTu = Kmat.T @ u
        v = q / torch.clamp(KTu, min=1e-12)
    pi = torch.diag(u) @ Kmat @ torch.diag(v)
    return pi

def soft_assignment_plan(p: torch.Tensor, C: torch.Tensor, eps: float = 0.05) -> torch.Tensor:
    """
    Returns soft assignment weights pi (K, P).
    """
    logits = -C / max(eps, 1e-6)
    logits = logits - logits.max(dim=1, keepdim=True).values
    weights = torch.exp(logits)
    weights = weights / torch.clamp(weights.sum(dim=1, keepdim=True), min=1e-12)
    # p is (K,) - keyword weights
    pi = p.view(-1, 1) * weights
    return pi

def softmin_loss(p: torch.Tensor, C: torch.Tensor, eps: float = 0.05) -> torch.Tensor:
    """
    Free Energy Loss for Soft K-Means (Minimizes the soft distance).
    L = sum_k p_k * [ -eps * log( sum_j exp(-C_kj / eps) ) ]
    """
    # C: (K, P)
    # 1. Compute LSE over prototypes for each keyword
    #    LSE = max + log(sum(exp(x-max)))
    neg_C_eps = -C / max(eps, 1e-6)
    max_val = neg_C_eps.max(dim=1, keepdim=True).values
    
    # log_sum_exp
    lse = max_val + torch.log(torch.sum(torch.exp(neg_C_eps - max_val), dim=1, keepdim=True) + 1e-12)
    
    # Free energy = -eps * LSE
    free_energy = -eps * lse.squeeze(1) # (K,)
    
    # Weighted average by keyword importance p
    # p is usually uniform or provided weights
    loss = torch.sum(p * free_energy)
    return loss

def learn_ot_prototypes_and_alpha(
    embs_list: list[np.ndarray],   # list of (K,M)
    w_list: list[np.ndarray],      # list of (K,)
    num_prototypes: int = 64,
    steps: int = 300,
    lr: float = 5e-2,
    eps: float = 0.05,
    sinkhorn_iters: int = 60,
    seed: int = 42,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Learn prototype points Y (P,M) and compute alpha_d (N,P) via OT column marginals.
    Each domain d: OT between keyword measure (p_d over K points) and uniform over prototypes.
    Objective: minimize sum_d <pi_d, C_d> + eps*KL(pi_d).
    Returns:
      prototypes: (P,M) float32
      alpha: (N,P) float32 (simplex)
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    N = len(embs_list)
    # K = embs_list[0].shape[0] # K varies per domain
    M = embs_list[0].shape[1]
    P = num_prototypes

    Xs = [torch.tensor(E, dtype=torch.float32, device=device) for E in embs_list]
    ps = [torch.tensor(w, dtype=torch.float32, device=device) for w in w_list]

    # --- Optimization: Better Initialization with K-Means ---
    pool = np.concatenate(embs_list, axis=0)
    print(f"[kw_ot] Initializing {P} prototypes from {pool.shape[0]} keywords via K-Means...")
    try:
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=P, n_init=10, random_state=seed)
        kmeans.fit(pool)
        init_Y = kmeans.cluster_centers_
    except ImportError:
        print("[kw_ot] sklearn not found, falling back to random initialization.")
        idx = np.random.choice(pool.shape[0], size=P, replace=False) if pool.shape[0] >= P else np.random.choice(pool.shape[0], size=P, replace=True)
        init_Y = pool[idx]

    # Normalize initial prototypes to match the embedding space (unit sphere)
    init_Y = init_Y / (np.linalg.norm(init_Y, axis=1, keepdims=True) + 1e-12)
    Y = torch.tensor(init_Y, dtype=torch.float32, device=device, requires_grad=True)  # (P,M)

    q = torch.full((P,), 1.0 / P, dtype=torch.float32, device=device)
    opt = torch.optim.Adam([Y], lr=lr)

    print(f"[kw_ot] Starting training... eps={eps}, lr={lr} (Mode: Soft Assignment)")

    for step in range(1, steps + 1):
        opt.zero_grad()
        loss = 0.0
        # Accumulate gradients
        for d in range(N):
            X = Xs[d]  # (K,M)
            p = ps[d]  # (K,)
            # cost: squared Euclidean
            C = torch.cdist(X, Y, p=2).pow(2)  # (K,P)
            
            # Use SoftMin Loss (Free Energy)
            # This is cleaner for optimization than sum(pi*C)
            d_loss = softmin_loss(p, C, eps=eps)
            loss = loss + d_loss
            
        loss = loss / N
        loss.backward()
        opt.step()
        
        # Project prototypes back to unit sphere (Projected Gradient Descent)
        with torch.no_grad():
            Y.copy_(F.normalize(Y, p=2, dim=1))

        if step % 50 == 0 or step == 1:
            # --- Diagnostic Logging ---
            with torch.no_grad():
                # Compute stats using the plan for logging
                stacked_alphas = []
                for d in range(N):
                    X = Xs[d]
                    p = ps[d]
                    C_ = torch.cdist(X, Y, p=2).pow(2)
                    pi_ = soft_assignment_plan(p, C_, eps=eps) # Use plan for stats
                    a_ = pi_.sum(dim=0)
                    stacked_alphas.append(a_)
                stacked_alphas = torch.stack(stacked_alphas, dim=0) # (N, P)

                # alpha_var: variance across the prototype dimension (are some prototypes used more?)
                # We want the variance across N domains for each prototype to be high (specificity)
                # Or simply check if prototypes are collapsed (using var of alphas).
                # User request: alpha_raw.var(dim=0).mean() -> variance of recurrence of each prototype across domains
                alpha_var = stacked_alphas.var(dim=0).mean()

                # alpha_entropy: (-alpha*log(alpha)).sum(dim=1).mean() -> avg entropy per domain
                # high entropy = domain matches everything equally (bad)
                # low entropy = domain matches specific prototypes (good)
                ent_vals = -stacked_alphas * torch.log(stacked_alphas + 1e-12)
                alpha_entropy = ent_vals.sum(dim=1).mean()

                proto_norm = Y.norm(dim=1).mean()
                
            print(f"[kw_ot] step={step} loss={float(loss.item()):.6f} "
                  f"a_var={float(alpha_var):.6f} a_ent={float(alpha_entropy):.4f} p_norm={float(proto_norm):.4f}")

    # Compute alpha for each domain
    alpha = []
    with torch.no_grad():
        for d in range(N):
            X = Xs[d]
            p = ps[d]
            C = torch.cdist(X, Y, p=2).pow(2)
            pi = soft_assignment_plan(p, C, eps=eps)
            a = torch.sum(pi, dim=0)  # (P,)
            a = a / torch.clamp(a.sum(), min=1e-12)
            alpha.append(a.cpu().numpy().astype(np.float32))
    alpha = np.stack(alpha, axis=0)  # (N,P)
    return Y.detach().cpu().numpy().astype(np.float32), alpha

def estimate_domain_gaussians(
    embs_list: list[np.ndarray],
    w_list: list[np.ndarray],
    reg: float = 1e-5
) -> tuple[np.ndarray, np.ndarray]:
    """
    Estimate Gaussian (mu, Sigma) for each domain's keywords.
    embs_list: list of (K_i, M)
    w_list: list of (K_i,)
    Returns:
      mus: (N, M)
      sigmas: (N, M, M)
    """
    N = len(embs_list)
    M = embs_list[0].shape[1]
    
    mus = []
    sigmas = []
    
    for i in range(N):
        X = embs_list[i]  # (K, M)
        w = w_list[i]     # (K,)
        w = w / np.maximum(np.sum(w), 1e-12)
        
        # Weighted mean
        mu = np.average(X, axis=0, weights=w) # (M,)
        mus.append(mu)
        
        # Weighted covariance
        Xc = X - mu
        # (K,M).T * (K,1) * (K,M) -> (M,M)
        # S = (Xc.T * w) @ Xc
        # Or faster:
        Cov = np.einsum('ki,k,kj->ij', Xc, w, Xc)
        # Regularize
        Cov = Cov + np.eye(M) * reg
        sigmas.append(Cov)
        
    return np.array(mus, dtype=np.float32), np.array(sigmas, dtype=np.float32)
