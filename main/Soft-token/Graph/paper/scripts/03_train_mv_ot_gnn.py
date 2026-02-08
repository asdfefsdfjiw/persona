# paper/scripts/03_train_mv_ot_gnn.py
from __future__ import annotations
import argparse
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.mv_utils import (
    build_dense_adj, sparsemax, hsic_gaussian, vicreg_loss, sinkhorn_barycenter_1d
)

class RelAttnLayer(nn.Module):
    """
    Reliability-tempered sparse attention over graph edges (dense adj for N<=200).
    """
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.Q = nn.Linear(in_dim, out_dim, bias=False)
        self.K = nn.Linear(in_dim, out_dim, bias=False)
        self.V = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, h: torch.Tensor, A: torch.Tensor, r: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
        """
        h: (N,Din)
        A: (N,N) normalized adjacency weights
        r: (N,) reliability
        """
        N = h.shape[0]
        q = self.Q(h)  # (N,D)
        k = self.K(h)
        v = self.V(h)

        # scaled dot-product logits
        logits = (q @ k.T) / math.sqrt(q.shape[1] + 1e-12)  # (N,N)

        # reliability tempering: + beta * log(r_i r_j)
        rr = torch.clamp(r, 1e-6, 1.0)
        log_rr = torch.log(rr)
        logits = logits + beta * (log_rr.view(N, 1) + log_rr.view(1, N))

        # mask by adjacency: set logits to -inf where A==0
        mask = (A > 0).float()
        logits = logits * mask + (1.0 - mask) * (-1e9)

        # sparse attention
        alpha = sparsemax(logits, dim=1)  # (N,N) sparse rows

        # incorporate edge weights A multiplicatively (prob graph)
        alpha = alpha * A
        alpha = alpha / torch.clamp(alpha.sum(dim=1, keepdim=True), min=1e-12)

        out = alpha @ v
        return out

class MVOTGNN(nn.Module):
    def __init__(self, view_dims: dict[str, int], hid: int = 128, zdim: int = 256):
        super().__init__()
        self.view_names = list(view_dims.keys())
        self.enc = nn.ModuleDict({v: nn.Linear(view_dims[v], hid) for v in self.view_names})
        self.attn = nn.ModuleDict({v: RelAttnLayer(hid, hid) for v in self.view_names})
        self.proj = nn.ModuleDict({v: nn.Linear(hid, zdim) for v in self.view_names})
        self.fuse_proj = nn.Linear(zdim, zdim)

    def forward(self, X_views: dict[str, torch.Tensor], A_views: dict[str, torch.Tensor],
                r_views: dict[str, torch.Tensor], beta: float = 1.0) -> dict:
        z_views = {}
        for v in self.view_names:
            x = X_views[v]
            h = F.relu(self.enc[v](x))
            h = self.attn[v](h, A_views[v], r_views[v], beta=beta)
            z = self.proj[v](h)
            z_views[v] = z
        return z_views

def info_nce(zv: torch.Tensor, z: torch.Tensor, temp: float = 0.2) -> torch.Tensor:
    """
    Contrast zv (N,D) with fused z (N,D). Positive: same index.
    """
    zvn = F.normalize(zv, dim=1)
    zn = F.normalize(z, dim=1)
    logits = (zvn @ zn.T) / max(temp, 1e-6)  # (N,N)
    labels = torch.arange(z.shape[0], device=z.device)
    return F.cross_entropy(logits, labels)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views_pt", type=str, required=True)
    ap.add_argument("--graphs_pt", type=str, required=True)
    ap.add_argument("--out", type=str, default="domain_embeddings_paper.pt")
    ap.add_argument("--epochs", type=int, default=2500)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--fusion", type=str, default="ot", choices=["mean", "ot"])
    ap.add_argument("--ot_eps", type=float, default=0.05)
    ap.add_argument("--ot_iters", type=int, default=25)
    ap.add_argument("--align_temp", type=float, default=0.2)
    ap.add_argument("--lambda_align", type=float, default=1.0)
    ap.add_argument("--lambda_vicreg", type=float, default=0.2)
    ap.add_argument("--lambda_hsic", type=float, default=0.05)
    ap.add_argument("--lambda_recon", type=float, default=0.1) # Reduce from 1.0 to 0.1
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    vb = torch.load(args.views_pt, map_location="cpu")
    gb = torch.load(args.graphs_pt, map_location="cpu")

    domains = vb["domains"]
    views = vb["views"]
    reliab = vb["reliability"]
    graphs = gb["graphs"]
    N = len(domains)

    # Build dense adj per view
    X_views = {}
    A_views = {}
    r_views = {}
    view_dims = {}

    for v, X in views.items():
        X_views[v] = X.to(device)
        r_views[v] = reliab[v].to(device)
        view_dims[v] = X.shape[1]

        # If graphs contain edges/weights, build A_norm
        g = graphs[v]
        edges = g["edges"].numpy()
        weights = g["weights"].numpy()
        A = build_dense_adj(N, edges, weights, self_loop_weight=1.0).to(device)
        A_views[v] = A

    model = MVOTGNN(view_dims=view_dims, hid=128, zdim=256).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    view_names = list(view_dims.keys())
    

    best_loss = float('inf')
    best_state = None

    for ep in range(1, args.epochs + 1):
        model.train()
        z_views = model(X_views, A_views, r_views, beta=args.beta)  # dict v -> (N,256)

        # Reliability-based fusion weights w_i^(v)
        # w_i^(v) = r_i^(v)^kappa / sum
        kappa = 2.0
        R = torch.stack([torch.clamp(r_views[v], 1e-6, 1.0).pow(kappa) for v in view_names], dim=1)  # (N,V)
        W = R / torch.clamp(R.sum(dim=1, keepdim=True), min=1e-12)  # (N,V)

        # Fuse
        if args.fusion == "mean":
            z_fused = 0.0
            for vi, v in enumerate(view_names):
                z_fused = z_fused + W[:, vi:vi+1] * z_views[v]
            z_fused = model.fuse_proj(z_fused)
        else:
            # OT barycenter fusion on simplex bins (1D Sinkhorn) using 256 bins
            mus = []
            for v in view_names:
                mu = F.softmax(z_views[v], dim=1)  # (N,256) simplex
                mus.append(mu)
            bar = sinkhorn_barycenter_1d(mus, weights=W, eps=args.ot_eps, iters=args.ot_iters)  # (N,256)
            # map barycenter measure back to vector space (logits-like)
            z_fused = torch.log(torch.clamp(bar, min=1e-12))
            z_fused = model.fuse_proj(z_fused)

 
        A_avg = torch.zeros((N, N), device=device)
        for v in view_names:
            A_avg = A_avg + A_views[v]
        A_avg = A_avg / len(view_names)
        A_target = (A_avg > 0).float()

        logits = z_fused @ z_fused.T
        loss_recon = F.binary_cross_entropy_with_logits(logits, A_target)

        loss_align = 0.0
        for v in view_names:
            loss_align = loss_align + info_nce(z_views[v], z_fused, temp=args.align_temp)
        loss_align = loss_align / len(view_names)

        z_mean = 0.0
        for vi, v in enumerate(view_names):
            z_mean = z_mean + W[:, vi:vi+1] * z_views[v]
        loss_vic = vicreg_loss(z_mean, z_fused, sim_w=1.0, var_w=1.0, cov_w=0.04)

        loss_hsic = 0.0
        for i in range(len(view_names)):
            for j in range(i + 1, len(view_names)):
                loss_hsic = loss_hsic + hsic_gaussian(z_views[view_names[i]], z_views[view_names[j]])
        if len(view_names) > 1:
            loss_hsic = loss_hsic / (len(view_names) * (len(view_names) - 1) / 2)

        loss = (args.lambda_recon * loss_recon
                + args.lambda_align * loss_align
                + args.lambda_vicreg * loss_vic
                + args.lambda_hsic * loss_hsic)

        opt.zero_grad()
        loss.backward()
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        scheduler.step()

        # Save best model state
        if loss.item() < best_loss:
            best_loss = loss.item()
            # COPY the state dict to avoid reference issues
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if ep % 200 == 0 or ep == 1:
            curr_lr = opt.param_groups[0]['lr']
            print(f"[paper] ep={ep} lr={curr_lr:.6f} loss={loss.item():.6f} "
                  f"recon={loss_recon.item():.4f} align={loss_align.item():.4f} "
                  f"vic={loss_vic.item():.4f} hsic={loss_hsic.item():.4f}")

    # Load best model for inference
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Loaded best model from training history (loss={best_loss:.6f})")

    model.eval()
    with torch.no_grad():
        z_views = model(X_views, A_views, r_views, beta=args.beta)

        # Fuse final
        kappa = 2.0
        R = torch.stack([torch.clamp(r_views[v], 1e-6, 1.0).pow(kappa) for v in view_names], dim=1)
        W = R / torch.clamp(R.sum(dim=1, keepdim=True), min=1e-12)

        if args.fusion == "mean":
            z_fused = 0.0
            for vi, v in enumerate(view_names):
                z_fused = z_fused + W[:, vi:vi+1] * z_views[v]
            z_fused = model.fuse_proj(z_fused)
        else:
            mus = [F.softmax(z_views[v], dim=1) for v in view_names]
            bar = sinkhorn_barycenter_1d(mus, weights=W, eps=args.ot_eps, iters=args.ot_iters)
            z_fused = model.fuse_proj(torch.log(torch.clamp(bar, min=1e-12)))

        out = {
            "domains": domains,
            "z": z_fused.cpu(),
            "view_names": view_names,
            "reliability": {v: r_views[v].detach().cpu() for v in view_names},
            "weights": W.detach().cpu(),
        }
        torch.save(out, args.out)
        print(f"Saved embeddings to {args.out} (N={N}, dim={z_fused.shape[1]})")

if __name__ == "__main__":
    main()


"""
python paper/scripts/01_build_views_from_csv.py \
  --csv /path/to/domain_analysis_results_3.csv \
  --out views.pt --do_whiten 1

python paper/scripts/02_build_prob_graph.py \
  --views_pt views.pt --out graphs.pt --topk 8

python paper/scripts/03_train_mv_ot_gnn.py \
  --views_pt views.pt --graphs_pt graphs.pt \
  --out domain_embeddings_paper.pt \
  --device cpu --fusion ot
"""