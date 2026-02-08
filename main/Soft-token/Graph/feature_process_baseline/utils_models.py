# baseline/utils_models.py
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

class GCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # adj: (N,N) normalized
        return self.lin(adj @ x)

class SimpleGAE(nn.Module):
    """
    Baseline Graph Autoencoder:
    - 2-layer GCN encoder
    - inner product decoder
    """
    def __init__(self, in_dim: int, hid: int = 128, z_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.g1 = GCNLayer(in_dim, hid)
        self.g2 = GCNLayer(hid, z_dim)
        self.dropout = dropout

    def encode(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.g1(x, adj))
        h = F.dropout(h, p=self.dropout, training=self.training)
        z = self.g2(h, adj)
        return z

    def decode_logits(self, z: torch.Tensor) -> torch.Tensor:
        return z @ z.T  # (N,N)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        z = self.encode(x, adj)
        return z
