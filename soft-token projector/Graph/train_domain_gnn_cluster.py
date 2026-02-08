import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import argparse
import time

try:
    import matplotlib
    matplotlib.use('Agg') # backend for server without display
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False



class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x, adj):
        # axw
        support = torch.mm(x, self.weight)
        output = torch.spmm(adj, support)
        if self.bias is not None:
            return output + self.bias
        else:
            return output

class GCN_AutoEncoder(nn.Module):
    def __init__(self, nfeat, nhid, n_embedding):
        super(GCN_AutoEncoder, self).__init__()
        self.gc1 = GraphConvolution(nfeat, nhid)
        self.gc2 = GraphConvolution(nhid, n_embedding)
        self.dropout = 0.5

    def encode(self, x, adj):
        x = F.relu(self.gc1(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        z = self.gc2(x, adj)
        return z

    def forward(self, x, adj):
        z = self.encode(x, adj)
        adj_recon = torch.mm(z, z.t())
        return adj_recon, z

def normalize_adj(adj):
    """Symmetrically normalize adjacency matrix."""
    adj = adj + torch.eye(adj.shape[0]).to(adj.device)
    rowsum = adj.sum(1)
    d_inv_sqrt = torch.pow(rowsum, -0.5)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = torch.diag(d_inv_sqrt)
    return torch.mm(torch.mm(d_mat_inv_sqrt, adj), d_mat_inv_sqrt)

def construct_graph(features, k=5, threshold=0.5):
    """Construct K-NN graph based on feature cosine similarity."""
    norms = torch.norm(features, p=2, dim=1, keepdim=True)
    features_norm = features / (norms + 1e-8)
    sim_matrix = torch.mm(features_norm, features_norm.t())
    
    adj = torch.zeros_like(sim_matrix)
    topk_values, topk_indices = torch.topk(sim_matrix, k=k+1, dim=1)
    
    for i in range(len(features)):
        for j_idx in range(1, k+1):
            neighbor = topk_indices[i, j_idx]
            adj[i, neighbor] = 1.0
            adj[neighbor, i] = 1.0
            
    mask = sim_matrix > threshold
    adj[mask] = 1.0
    adj.fill_diagonal_(0)
    return adj

# ================================
# Main Execution
# ================================

def get_device(device_type, device_id):
    """
    Select device based on user preference.
    """
    if device_type == "cpu":
        return torch.device("cpu")
        
    if device_type == "npu":
        try:
            import torch_npu
            from torch_npu.contrib import transfer_to_npu
            print("Successfully imported torch_npu")
            return torch.device(f"npu:{device_id}")
        except ImportError:
            print("Error: torch_npu not found. Please install it or use cuda/cpu.")
            raise
            
    if device_type == "cuda":
        if not torch.cuda.is_available():
            print("Error: CUDA requested but not available.")
            raise RuntimeError("CUDA unavailable")
        return torch.device(f"cuda:{device_id}")
        
    return torch.device("cpu") # fallback

def main():
    parser = argparse.ArgumentParser(description="Train Domain GNN on Cluster")
    parser.add_argument("--data_path", type=str, default="domain_graph_data.pt", help="Path to aggregated features")
    parser.add_argument("--output_path", type=str, default="domain_embeddings.pt", help="Output path")
    
    # Cluster specific args
    parser.add_argument("--device_type", type=str, default="cuda", choices=["cuda", "npu", "cpu"], help="Type of accelerator to use")
    parser.add_argument("--device_id", type=int, default=0, help="ID of the GPU/NPU to use (e.g. 0)")
    
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--embedding_dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=0.01)
    
    args = parser.parse_args()

    print(f"Configuring device: {args.device_type}:{args.device_id}...")
    try:
        device = get_device(args.device_type, args.device_id)
        print(f"Using device: {device}")
    except Exception as e:
        print(f"Failed to setup device: {e}")
        return

    if not os.path.exists(args.data_path):
        print(f"Error: Data file {args.data_path} not found.")
        return
        
    print(f"Loading data from {args.data_path}...")
    data_pkg = torch.load(args.data_path, map_location='cpu') # Load to CPU first
    features = data_pkg["features"].to(device)
    domain_names = data_pkg["domain_names"]
    
    print(f"Loaded {len(domain_names)} domains. Feature dim: {features.shape[1]}")
    
    print("Constructing Graph...")
    raw_adj = construct_graph(features, k=3, threshold=0.7).to(device)
    adj_norm = normalize_adj(raw_adj)
    print(f"Graph edges: {int(raw_adj.sum() / 2)}")
    
    model = GCN_AutoEncoder(
        nfeat=features.shape[1],
        nhid=args.hidden_dim,
        n_embedding=args.embedding_dim
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print(f"Starting training for {args.epochs} epochs...")
    model.train()
    start_time = time.time()
    
    for epoch in range(args.epochs):
        optimizer.zero_grad()
        adj_recon, z = model(features, adj_norm)
        
        # Loss: BCE on adjacency reconstruction
        # Flatten for loss calculation
        loss = F.binary_cross_entropy_with_logits(adj_recon.view(-1), raw_adj.view(-1))
        
        loss.backward()
        optimizer.step()
        
        if epoch % 100 == 0:
            print(f"Epoch {epoch}: Loss {loss.item():.6f}")
            
    print(f"Training finished in {time.time() - start_time:.2f}s")
    
    model.eval()
    with torch.inference_mode(): # Portable alternative to torch.no_grad that works on NPU/CUDA
        _, embeddings = model(features, adj_norm)
    
    # Move results to CPU for saving
    output_pkg = {
        "domain_names": domain_names,
        "embeddings": embeddings.cpu(),
        "model_state": model.state_dict(),
        "input_features": features.cpu(),
        "params": vars(args)
    }
    
    torch.save(output_pkg, args.output_path)
    print(f"Saved embeddings to {args.output_path}")

    if HAS_PLOT:
        try:
            print("Generating t-SNE visualization...")
            z_np = embeddings.cpu().numpy()
            perplexity = min(5, len(domain_names) - 1)
            tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, init='pca', learning_rate='auto')
            z_2d = tsne.fit_transform(z_np)
            
            plt.figure(figsize=(12, 10))
            plt.scatter(z_2d[:, 0], z_2d[:, 1], c='blue', alpha=0.6)
            
            for i, name in enumerate(domain_names):
                plt.text(z_2d[i, 0]+0.02, z_2d[i, 1]+0.02, name, fontsize=9)
                
            plt.title(f"Domain Embeddings (Dim={args.embedding_dim})")
            plot_path = args.output_path.replace(".pt", ".png")
            plt.savefig(plot_path)
            print(f"Saved plot to {plot_path}")
        except Exception as e:
            print(f"Visualization warning: {e}")
    else:
        print("Skipping visualization (matplotlib/sklearn not found)")

if __name__ == "__main__":
    main()
