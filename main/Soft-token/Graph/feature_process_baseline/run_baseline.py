# baseline/run_baseline.py
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from utils_preprocess import preprocess_features_baseline
from utils_graph import cosine_distance_matrix, build_knn_graph_from_distance, symmetrize_edges
from utils_models import SimpleGAE

def build_adj_from_edges(N: int, edges: np.ndarray, weights: np.ndarray) -> torch.Tensor:
    A = np.zeros((N, N), dtype=np.float32)
    E = edges.shape[1]
    for e in range(E):
        i, j = int(edges[0, e]), int(edges[1, e])
        A[i, j] = max(A[i, j], float(weights[e]))
    # normalize: D^-1/2 A D^-1/2
    D = np.sum(A, axis=1, keepdims=True)
    D_inv_sqrt = 1.0 / np.sqrt(np.maximum(D, 1e-12))
    A_norm = D_inv_sqrt * A * D_inv_sqrt.T
    return torch.tensor(A_norm, dtype=torch.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, required=True)
    ap.add_argument("--out", type=str, default="domain_embeddings_baseline.pt")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    df = pd.read_csv(args.csv)
    domains = df["domain"].tolist()

    # Baseline: use all numeric columns except domain
    drop_cols = ["domain"]
    X = df.drop(columns=drop_cols).to_numpy(dtype=np.float32)
    Xp = preprocess_features_baseline(X, do_robust=True, do_l2=True)

    # Build graph by cosine distance
    D = cosine_distance_matrix(Xp)
    edges, weights = build_knn_graph_from_distance(D, k=args.k, self_loops=False)
    edges, weights = symmetrize_edges(edges, weights, N=len(domains))
    adj = build_adj_from_edges(len(domains), edges, weights)

    x = torch.tensor(Xp, dtype=torch.float32)
    device = torch.device(args.device)
    x = x.to(device)
    adj = adj.to(device)

    model = SimpleGAE(in_dim=x.shape[1], hid=128, z_dim=256, dropout=0.1).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Target adjacency (binary from weights>0)
    A_target = (adj > 0).float()

    for ep in range(1, args.epochs + 1):
        model.train()
        z = model(x, adj)
        logits = model.decode_logits(z)
        loss = F.binary_cross_entropy_with_logits(logits, A_target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if ep % 200 == 0 or ep == 1:
            print(f"[baseline] epoch={ep} loss={loss.item():.6f}")

    model.eval()
    with torch.no_grad():
        z = model.encode(x, adj).cpu()

    torch.save({"domains": domains, "z": z}, args.out)
    print(f"Saved: {args.out}  (N={len(domains)}, dim={z.shape[1]})")

if __name__ == "__main__":
    main()
