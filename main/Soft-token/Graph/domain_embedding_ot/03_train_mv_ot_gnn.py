#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import math
import time
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from mv_utils import entmax15, sparsemax, hsic_rbf


def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_cost_matrix(K: int, device: torch.device) -> torch.Tensor:
    idx = torch.arange(K, device=device, dtype=torch.float32)
    C = (idx[:, None] - idx[None, :]) ** 2
    C = C / (C.max() + 1e-12)
    return C


def barycenter_entropic(measures: List[torch.Tensor], weights: torch.Tensor, C: torch.Tensor, eps: float = 0.05, n_iter: int = 50) -> torch.Tensor:
    """Compute entropic Wasserstein barycenter of a list of histograms.
    measures: list of (K,) sums to 1
    weights: (V,) sums to 1
    returns barycenter (K,)

    This is a lightweight fixed-point scheme suitable for small K=256.
    """
    V = len(measures)
    K = measures[0].numel()
    Kmat = torch.exp(-C / eps)  # (K,K)

    # initialize barycenter as uniform
    q = torch.full((K,), 1.0 / K, device=measures[0].device, dtype=measures[0].dtype)

    # u_v, v_v scalings
    u = [torch.ones_like(q) for _ in range(V)]
    v = [torch.ones_like(q) for _ in range(V)]

    for _ in range(n_iter):
        # update u,v for each measure
        for t in range(V):
            a = measures[t]
            u[t] = a / (Kmat @ v[t] + 1e-12)
            v[t] = q / (Kmat.t() @ u[t] + 1e-12)

        # update barycenter q via weighted geometric mean of transported marginals
        # q <- prod_t (K^T u_t)^{w_t}
        log_q = 0.0
        for t in range(V):
            marg = (Kmat.t() @ u[t]).clamp(min=1e-12)
            log_q = log_q + weights[t] * torch.log(marg)
        q = torch.exp(log_q)
        q = q / (q.sum() + 1e-12)

    return q


class ViewEncoder(nn.Module):
    def __init__(self, in_dim: int, hid: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.ReLU(),
            nn.Linear(hid, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RelSparseAttnLayer(nn.Module):
    """One-layer message passing with sparse attention on a probabilistic graph."""

    def __init__(self, d: int, attn: str = "entmax15", beta: float = 1.0):
        super().__init__()
        self.Q = nn.Linear(d, d, bias=False)
        self.K = nn.Linear(d, d, bias=False)
        self.V = nn.Linear(d, d, bias=False)
        self.beta = beta
        self.attn = attn

    def _norm(self, logits: torch.Tensor) -> torch.Tensor:
        if self.attn == "sparsemax":
            return sparsemax(logits, dim=-1)
        # default entmax15
        return entmax15(logits, dim=-1)

    def forward(self, h: torch.Tensor, Pi: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """h: (N,D), Pi: (N,N) edge probabilities, r: (N,) reliability"""
        N, D = h.shape
        Qh = self.Q(h)
        Kh = self.K(h)
        Vh = self.V(h)

        # attention logits (dense N x N)
        scores = (Qh @ Kh.t()) / math.sqrt(D)

        # reliability tempering
        rho = torch.sqrt(r[:, None] * r[None, :]).clamp(min=1e-12)
        scores = scores + self.beta * torch.log(rho)

        # probabilistic graph mask: add log Pi as bias (encourage high-prob edges)
        scores = scores + torch.log(Pi.clamp(min=1e-12))

        scores.fill_diagonal_(-1e9)
        A = self._norm(scores)  # (N,N) sparse-ish

        out = A @ Vh
        return out


def info_nce(view_z: torch.Tensor, fused_z: torch.Tensor, temp: float = 0.2) -> torch.Tensor:
    """Align view_z with fused_z (N,D)."""
    vz = F.normalize(view_z, dim=1)
    fz = F.normalize(fused_z, dim=1)
    logits = vz @ fz.t() / temp
    labels = torch.arange(vz.size(0), device=vz.device)
    return F.cross_entropy(logits, labels)


def vicreg_loss(z: torch.Tensor, sim_w: float = 0.0, var_w: float = 1.0, cov_w: float = 1.0, eps: float = 1e-4) -> torch.Tensor:
    """A minimal VICReg-style regularizer for a single embedding matrix.
    - We skip invariance term (sim_w=0) because we already have contrastive alignment.
    """
    N, D = z.shape

    # variance term
    std = torch.sqrt(z.var(dim=0) + eps)
    var_loss = torch.mean(F.relu(1.0 - std))

    # covariance term
    zc = z - z.mean(dim=0)
    cov = (zc.t() @ zc) / (N - 1 + 1e-12)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag ** 2).sum() / D

    return var_w * var_loss + cov_w * cov_loss


def bernoulli_link_nll(z: torch.Tensor, Pi: torch.Tensor) -> torch.Tensor:
    """Structure loss: encourage sigmoid(z z^T) to match Pi.
    Pi is edge probability target.
    """
    logits = z @ z.t()
    logits.fill_diagonal_(-1e9)
    pred = torch.sigmoid(logits)
    # binary cross entropy with soft targets
    return F.binary_cross_entropy(pred, Pi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views_pt", type=str, default="views.pt")
    ap.add_argument("--graphs_pt", type=str, default="graphs.pt")
    ap.add_argument("--out", type=str, default="domain_embeddings.pt")

    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)

    ap.add_argument("--attn", type=str, default="entmax15", choices=["entmax15", "sparsemax"])
    ap.add_argument("--beta", type=float, default=1.0)

    ap.add_argument("--ot_eps", type=float, default=0.05)
    ap.add_argument("--ot_iter", type=int, default=30)
    ap.add_argument("--bar_iter", type=int, default=30)
    ap.add_argument("--kappa", type=float, default=1.0)

    ap.add_argument("--lam_struct", type=float, default=1.0)
    ap.add_argument("--lam_align", type=float, default=1.0)
    ap.add_argument("--lam_anti", type=float, default=0.2)
    ap.add_argument("--lam_hsic", type=float, default=0.1)

    ap.add_argument("--log_every", type=int, default=100)

    args = ap.parse_args()
    set_seed(args.seed)

    device = torch.device(args.device)

    views_pkg = torch.load(args.views_pt, map_location="cpu")
    graphs_pkg = torch.load(args.graphs_pt, map_location="cpu")

    domain_names = views_pkg["domain_names"]
    views: Dict[str, dict] = views_pkg["views"]
    Pi_dict: Dict[str, dict] = graphs_pkg["Pi"]

    view_names = sorted(list(views.keys()))
    N = len(domain_names)

    # per-view encoders
    encoders = nn.ModuleDict()
    attn_layers = nn.ModuleDict()

    for vname in view_names:
        in_dim = int(views[vname]["X"].shape[1])
        encoders[vname] = ViewEncoder(in_dim=in_dim, hid=args.hid, out_dim=256)
        attn_layers[vname] = RelSparseAttnLayer(d=256, attn=args.attn, beta=args.beta)

    encoders.to(device)
    attn_layers.to(device)

    opt = torch.optim.Adam(list(encoders.parameters()) + list(attn_layers.parameters()), lr=args.lr)

    # OT cost
    C = build_cost_matrix(256, device)

    # training
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        opt.zero_grad()

        # encode each view and one message passing step
        Z_view = {}
        struct_losses = []
        align_losses = []

        # fused barycenter computed per node, from measures of all views
        # We first obtain view embeddings after propagation: z_i^(v)
        for vname in view_names:
            X = views[vname]["X"].to(device)
            r = views[vname]["r"].to(device)
            Pi = Pi_dict[vname]["Pi"].to(device)

            z0 = encoders[vname](X)  # (N,256)
            z1 = attn_layers[vname](z0, Pi=Pi, r=r)
            z = z0 + z1  # residual
            Z_view[vname] = z

            # structure loss per view
            struct_losses.append(bernoulli_link_nll(z, Pi))

        # compute fused embedding via OT barycenter per node
        fused = torch.zeros((N, 256), device=device)
        # weights per node per view from reliability
        r_mat = torch.stack([views[v]["r"].to(device) for v in view_names], dim=1)  # (N,V)
        w_mat = torch.softmax(args.kappa * torch.log(r_mat.clamp(min=1e-12)), dim=1)  # (N,V)

        # measures: softmax of each view embedding
        Mu = {v: torch.softmax(Z_view[v], dim=1) for v in view_names}

        for i in range(N):
            measures = [Mu[v][i] for v in view_names]
            weights = w_mat[i]
            mu_i = barycenter_entropic(measures, weights, C=C, eps=args.ot_eps, n_iter=args.bar_iter)
            # map barycenter back to vector space; simplest: inverse temperature log
            fused[i] = torch.log(mu_i.clamp(min=1e-12))

        # alignment losses: each view aligns to fused
        for vname in view_names:
            align_losses.append(info_nce(Z_view[vname], fused))

        # anti-collapse: apply to fused embedding
        anti = vicreg_loss(fused)

        # HSIC redundancy reduction among views (on their embeddings)
        hsic_terms = []
        for i, va in enumerate(view_names):
            for vb in view_names[i + 1 :]:
                hsic_terms.append(hsic_rbf(Z_view[va], Z_view[vb]))
        hsic = torch.stack(hsic_terms).mean() if hsic_terms else torch.tensor(0.0, device=device)

        loss = (
            args.lam_struct * torch.stack(struct_losses).mean()
            + args.lam_align * torch.stack(align_losses).mean()
            + args.lam_anti * anti
            + args.lam_hsic * hsic
        )

        loss.backward()
        opt.step()

        if epoch % args.log_every == 0 or epoch == 1:
            elapsed = time.time() - t0
            print(
                f"Epoch {epoch:5d} | loss={loss.item():.4f} | struct={torch.stack(struct_losses).mean().item():.4f} "
                f"| align={torch.stack(align_losses).mean().item():.4f} | anti={anti.item():.4f} | hsic={hsic.item():.4f} | {elapsed:.1f}s"
            )

    # save
    out = {
        "domain_names": domain_names,
        "embedding": fused.detach().cpu(),
        "view_names": view_names,
        "meta": vars(args),
    }
    torch.save(out, args.out)
    print(f"Saved embeddings to {args.out} | shape={out['embedding'].shape}")


if __name__ == "__main__":
    main()
