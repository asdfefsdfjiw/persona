#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time
import argparse
import random
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F



def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_sim_matrix(x: torch.Tensor) -> torch.Tensor:
    x = x / (x.norm(p=2, dim=1, keepdim=True) + 1e-8)
    return x @ x.t()


def build_weighted_knn_graph(sim: torch.Tensor, k: int = 5, threshold: float = 0.0) -> torch.Tensor:
    """
    Return weighted adjacency A (dense), with A[i,j] = sim(i,j) if connected, else 0.
    Symmetric.
    """
    n = sim.size(0)
    A = torch.zeros_like(sim)

    # kNN edges (exclude self by starting from 1)
    topv, topi = torch.topk(sim, k=min(k + 1, n), dim=1)
    for i in range(n):
        for t in range(1, topi.size(1)):
            j = int(topi[i, t])
            w = float(sim[i, j])
            if w >= threshold:
                A[i, j] = max(A[i, j], w)
                A[j, i] = max(A[j, i], w)

    # Optional: add any sim above threshold (dense threshold graph)
    if threshold > 0:
        mask = sim >= threshold
        A = torch.maximum(A, sim * mask.float())
        A.fill_diagonal_(0.0)

    return A


def normalize_adj(A: torch.Tensor) -> torch.Tensor:
    """
    Symmetric normalization: D^{-1/2} (A + I) D^{-1/2}
    """
    n = A.size(0)
    I = torch.eye(n, device=A.device, dtype=A.dtype)
    A_hat = A + I
    deg = A_hat.sum(dim=1)
    deg_inv_sqrt = torch.pow(deg + 1e-8, -0.5)
    D_inv_sqrt = torch.diag(deg_inv_sqrt)
    return D_inv_sqrt @ A_hat @ D_inv_sqrt


def sample_negative_edges(n: int, num_samples: int, pos_mask: torch.Tensor) -> torch.Tensor:
    """
    Sample (i,j) pairs where pos_mask[i,j]==0 and i!=j
    """
    # For small n, brute force is fine
    candidates = torch.nonzero((~pos_mask) & (~torch.eye(n, device=pos_mask.device, dtype=torch.bool)), as_tuple=False)
    if candidates.size(0) == 0:
        raise RuntimeError("No negative edges available to sample.")
    idx = torch.randint(0, candidates.size(0), (num_samples,), device=pos_mask.device)
    return candidates[idx]  # shape [num_samples, 2]

class GraphConvolution(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        # Dense graph: use mm (fast & safe on CUDA)
        return adj_norm @ self.lin(x)


class GCNEncoder(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int, emb_dim: int, dropout: float = 0.2):
        super().__init__()
        self.g1 = GraphConvolution(in_dim, hid_dim)
        self.g2 = GraphConvolution(hid_dim, emb_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.g1(x, adj_norm))
        h = F.dropout(h, p=self.dropout, training=self.training)
        z = self.g2(h, adj_norm)
        return z


def edge_logits(z: torch.Tensor, edges_ij: torch.Tensor) -> torch.Tensor:
    """
    z: [N, D]
    edges_ij: [E, 2] with (i,j)
    returns logits [E] via inner product
    """
    i = edges_ij[:, 0].long()
    j = edges_ij[:, 1].long()
    return (z[i] * z[j]).sum(dim=1)


def main():
    parser = argparse.ArgumentParser(description="Train Domain GAE (V100/CUDA)")
    parser.add_argument("--data_path", type=str, default="domain_graph_data.pt")
    parser.add_argument("--output_path", type=str, default="domain_embeddings.pt")

    parser.add_argument("--device_id", type=int, default=0)
    parser.add_argument("--use_norm_features", action="store_true", help="Use features_norm (recommended).")
    parser.add_argument("--k", type=int, default=5, help="kNN for graph construction")
    parser.add_argument("--threshold", type=float, default=0.0, help="Similarity threshold (0 disables extra threshold edges)")

    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--embedding_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.2)

    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--neg_ratio", type=int, default=1, help="#neg samples per positive edge")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_every", type=int, default=100)

    args = parser.parse_args()
    set_seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available. This script targets V100/CUDA.")

    device = torch.device(f"cuda:{args.device_id}")
    print(f"Using device: {device}")

    if not os.path.exists(args.data_path):
        raise FileNotFoundError(args.data_path)

    pkg = torch.load(args.data_path, map_location="cpu")
    domain_names = pkg["domain_names"]

    X = pkg["features_norm"] if args.use_norm_features else pkg["features_raw"]
    X = X.to(device)

    print(f"Loaded domains: {len(domain_names)} | Feature dim: {X.shape[1]}")


    sim = cosine_sim_matrix(X).detach()
    A = build_weighted_knn_graph(sim, k=args.k, threshold=args.threshold)
    A.fill_diagonal_(0.0)

    # Pos edges = A>0
    pos_mask = A > 0
    pos_edges = torch.nonzero(pos_mask, as_tuple=False)  # [E_pos, 2]
    # Remove duplicated symmetric edges for training (keep i<j to avoid double-count)
    pos_edges = pos_edges[pos_edges[:, 0] < pos_edges[:, 1]]

    if pos_edges.numel() == 0:
        raise RuntimeError("Graph has no positive edges. Lower threshold or increase k.")

    # Weighted adjacency for message passing
    adj_norm = normalize_adj(A)

    print(f"Graph: N={A.size(0)} | E_pos(undirected)={pos_edges.size(0)}")


    model = GCNEncoder(
        in_dim=X.shape[1],
        hid_dim=args.hidden_dim,
        emb_dim=args.embedding_dim,
        dropout=args.dropout
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)


    start = time.time()
    model.train()

    # Precompute pos edge weights (optional): use similarity as weight to emphasize strong relations
    pos_w = A[pos_edges[:, 0], pos_edges[:, 1]].clamp(min=0.0, max=1.0).detach()  # [E_pos]
    # Normalize weights to around 1.0 scale
    pos_w = (pos_w / (pos_w.mean() + 1e-8)).clamp(0.2, 5.0)

    for ep in range(1, args.epochs + 1):
        opt.zero_grad()
        z = model(X, adj_norm)

        # Positive
        pos_logit = edge_logits(z, pos_edges)
        pos_label = torch.ones_like(pos_logit)
        pos_loss = F.binary_cross_entropy_with_logits(pos_logit, pos_label, weight=pos_w)

        # Negative sampling
        num_neg = pos_edges.size(0) * args.neg_ratio
        neg_edges = sample_negative_edges(A.size(0), num_neg, pos_mask)
        neg_logit = edge_logits(z, neg_edges)
        neg_label = torch.zeros_like(neg_logit)
        neg_loss = F.binary_cross_entropy_with_logits(neg_logit, neg_label)

        loss = pos_loss + neg_loss
        loss.backward()
        opt.step()

        if ep % args.log_every == 0 or ep == 1:
            print(f"Epoch {ep:4d} | loss={loss.item():.6f} (pos={pos_loss.item():.6f}, neg={neg_loss.item():.6f})")

    print(f"Training finished in {time.time() - start:.2f}s")


    model.eval()
    with torch.inference_mode():
        Z = model(X, adj_norm)  # [N, 256]

    out = {
        "domain_names": domain_names,
        "embeddings": Z.detach().cpu(),
        "features_used": ("features_norm" if args.use_norm_features else "features_raw"),
        "adjacency_weighted": A.detach().cpu(),
        "adjacency_norm": adj_norm.detach().cpu(),
        "pos_edges_undirected": pos_edges.detach().cpu(),
        "params": vars(args),
        "meta": pkg.get("meta", {})
    }
    torch.save(out, args.output_path)
    print(f"Saved to: {args.output_path} | embeddings shape={out['embeddings'].shape}")


if __name__ == "__main__":
    main()

"""
python train_domain_gnn_gpu.py \
  --data_path domain_graph_data_gpt.pt \
  --output_path domain_embeddings_256.pt \
  --device_id 0 \
  --use_norm_features \
  --embedding_dim 256 \
  --hidden_dim 128 \
  --k 5 \
  --threshold 0.0 \
  --epochs 2000 \
  --lr 0.01 \
  --neg_ratio 1
"""