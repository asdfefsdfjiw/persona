# paper/scripts/02_build_prob_graph.py
from __future__ import annotations
import argparse
import numpy as np
import torch

from src.mv_utils import (
    js_divergence_matrix, cosine_distance_matrix,
    edge_prob_from_distance_and_reliability, topk_sparsify,
    wasserstein_distance_matrix_gaussian
)

SIMPLEX_VIEWS = {"E_dist", "I_dist", "Q_dist", "K_kw"}  # K_kw is simplex (alpha)
CONT_VIEWS = {"E_den", "P_ratio", "L_ratio", "L_scalar", "T_scalar"}  # preprocessed already

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views_pt", type=str, required=True)
    ap.add_argument("--out", type=str, default="graphs.pt")
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--a", type=float, default=2.0)
    ap.add_argument("--b", type=float, default=8.0)
    ap.add_argument("--c", type=float, default=1.0)
    args = ap.parse_args()

    blob = torch.load(args.views_pt, map_location="cpu")
    domains = blob["domains"]
    views = blob["views"]
    reliab = blob["reliability"]
    kw_info = blob.get("kw_info", None)
    N = len(domains)

    graphs = {}
    for name, X in views.items():
        Xn = X.numpy()
        # Distance computed on raw simplex for JS; but here we only stored processed features.
        # For robust practice: use cosine on processed, or store raw distributions too.
        # We'll use cosine on processed and JS only if K matches and X entries sum to ~0 (CLR) not simplex.
        # Therefore: we define distance based on processed features:
        D = cosine_distance_matrix(Xn)

        # edge probability uses reliability r
        r = reliab[name].numpy()
        Pi = edge_prob_from_distance_and_reliability(D, r, a=args.a, b=args.b, c=args.c)
        edges, weights = topk_sparsify(Pi, k=args.topk)
        graphs[name] = {
            "Pi": torch.tensor(Pi, dtype=torch.float32),
            "edges": torch.tensor(edges, dtype=torch.int64),
            "weights": torch.tensor(weights, dtype=torch.float32),
        }
        print(f"[graph] {name}: edges={edges.shape[1]} topk={args.topk}")
        
    # Special: G_kw (Gaussian Wasserstein) if available
    if kw_info is not None and "mus_g" in kw_info and "sigmas_g" in kw_info:
        name = "G_kw"
        print(f"[graph] Processing {name} (Wasserstein)...")
        mus = kw_info["mus_g"]
        sigmas = kw_info["sigmas_g"]
        
        # dist matrix
        D = wasserstein_distance_matrix_gaussian(mus, sigmas)
        
        # Reliability: reuse K_kw reliability or recompute?
        # Use K_kw reliability if available (same source data)
        if "K_kw" in reliab:
            r = reliab["K_kw"].numpy()
        else:
            r = np.ones((N,), dtype=np.float32) # fallback
            
        Pi = edge_prob_from_distance_and_reliability(D, r, a=args.a, b=args.b, c=args.c)
        edges, weights = topk_sparsify(Pi, k=args.topk)
        graphs[name] = {
            "Pi": torch.tensor(Pi, dtype=torch.float32),
            "edges": torch.tensor(edges, dtype=torch.int64),
            "weights": torch.tensor(weights, dtype=torch.float32),
        }
        print(f"[graph] {name}: edges={edges.shape[1]} topk={args.topk}")

    out = {"domains": domains, "graphs": graphs}
    torch.save(out, args.out)
    print(f"Saved graphs to {args.out}")

if __name__ == "__main__":
    main()
