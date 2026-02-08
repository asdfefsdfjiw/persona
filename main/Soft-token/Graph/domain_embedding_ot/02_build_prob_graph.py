#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from typing import Dict

import torch

from mv_utils import pairwise_js, pairwise_cosine_distance, sinkhorn_divergence


def build_cost_matrix(K: int, device: torch.device) -> torch.Tensor:
    # 1D grid cost on indices: C_ij = (i-j)^2
    idx = torch.arange(K, device=device, dtype=torch.float32)
    C = (idx[:, None] - idx[None, :]) ** 2
    C = C / (C.max() + 1e-12)
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views_pt", type=str, default="views.pt")
    ap.add_argument("--out", type=str, default="graphs.pt")
    ap.add_argument("--use_ot", type=int, default=0, help="1: use Sinkhorn divergence for continuous views too")
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--ot_iter", type=int, default=200)

    ap.add_argument("--a", type=float, default=2.0)
    ap.add_argument("--b", type=float, default=5.0)
    ap.add_argument("--c", type=float, default=1.0)
    ap.add_argument("--symmetrize", action="store_true")
    args = ap.parse_args()

    pkg = torch.load(args.views_pt, map_location="cpu")
    views: Dict[str, dict] = pkg["views"]
    domain_names = pkg["domain_names"]

    device = torch.device("cpu")
    N = len(domain_names)

    # build cost matrix for OT on 256 bins if needed
    C256 = build_cost_matrix(256, device)

    graphs = {"domain_names": domain_names, "Pi": {}, "meta": {"a": args.a, "b": args.b, "c": args.c, "use_ot": args.use_ot}}

    for vname, v in views.items():
        X = v["X"].to(device)
        r = v["r"].to(device)

        # distance
        if vname in ["I", "Q"]:
            # NOTE: after transforms, X is CLR zscore; we need original simplex to compute JS.
            # Here we approximate by mapping back via exp and renorm.
            P = torch.exp(X)
            P = P / (P.sum(dim=1, keepdim=True) + 1e-12)
            D = pairwise_js(P)
        elif vname == "E":
            # for entity: first dim is density; remaining dims correspond to CLR. We'll compute JS on dist part.
            Xdist = X[:, 1:]
            P = torch.exp(Xdist)
            P = P / (P.sum(dim=1, keepdim=True) + 1e-12)
            D = pairwise_js(P)
        else:
            # continuous views
            if args.use_ot:
                # map to simplex on 256 by padding/projection then Sinkhorn divergence
                # For simplicity: project to 256-d with linear pad if needed
                if X.size(1) != 256:
                    # zero pad
                    pad = torch.zeros((N, 256 - X.size(1))) if X.size(1) < 256 else None
                    X256 = torch.cat([X, pad], dim=1) if pad is not None else X[:, :256]
                else:
                    X256 = X
                Mu = torch.softmax(X256, dim=1)
                D = torch.zeros((N, N), dtype=torch.float32)
                for i in range(N):
                    for j in range(i + 1, N):
                        dij = sinkhorn_divergence(Mu[i], Mu[j], C256, eps=args.eps, n_iter=args.ot_iter)
                        D[i, j] = dij
                        D[j, i] = dij
            else:
                D = pairwise_cosine_distance(X)

        # reliability coupling
        rho = torch.sqrt(r[:, None] * r[None, :]).clamp(min=1e-12)
        log_rho = torch.log(rho)

        # probability
        Pi = torch.sigmoid(args.a - args.b * D + args.c * log_rho)
        Pi.fill_diagonal_(0.0)
        if args.symmetrize:
            Pi = 0.5 * (Pi + Pi.t())

        graphs["Pi"][vname] = {
            "Pi": Pi,
            "dist": D,
            "r": r,
        }

    torch.save(graphs, args.out)
    print(f"Saved probabilistic graphs to {args.out} | N={N} | views={list(graphs['Pi'].keys())}")


if __name__ == "__main__":
    main()
