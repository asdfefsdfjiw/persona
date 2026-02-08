import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import os
from config import Config
from model import MultiViewGraphRetriever

def load_data():
    if not os.path.exists(Config.PROCESSED_DATA_PATH):
        raise FileNotFoundError(f"Run data_processor.py first.")
    return torch.load(Config.PROCESSED_DATA_PATH)

def compute_confidence(count, tau=10.0):
    # Confidence w = count / (count + tau)
    # Topic is always 1.0 (or close to it)
    return count / (count + tau)

def build_multiview_adjacency(data, k=5):
    """
    Constructs the weighted Multi-view Consistency Graph.
    Uses 'topic' as the anchor (always reliable) plus other views weighted by their confidence.
    """
    n = len(data)
    
    # 1. Stack all feature tensors
    topic = torch.stack([d["topic"] for d in data])
    entity = torch.stack([d["entity"] for d in data])
    intent = torch.stack([d["intent"] for d in data])
    style = torch.stack([d["style"] for d in data])
    counts = torch.tensor([d["count"] for d in data])
    
    # 2. Compute Similarities for each view
    def get_sim(tensor):
        norm = tensor / (tensor.norm(dim=1, keepdim=True) + 1e-8)
        return torch.mm(norm, norm.t())
    
    sim_topic = get_sim(topic)
    sim_entity = get_sim(entity)
    sim_intent = get_sim(intent)
    sim_style = get_sim(style)
    
    # 3. Compute Confidences
    # Topic confidence is high (e.g., 1.0)
    # Entity/Intent/Style depend on sample count
    conf = compute_confidence(counts, Config.TAU).float() # (N,)
    
    # 4. Weighted Fusion of Adjacency
    # For edge (i, j), we check if BOTH i and j are confident in a view.
    # Weight_v(i,j) = conf_v(i) * conf_v(j)
    # For Topic, conf is 1.
    
    # We can perform batch outer product if N is small, or iterate. 
    # Since N ~ 30-100 domains, Matrix ops are fine.
    
    # Confidence Matrices (N, N)
    conf_mat = conf.unsqueeze(1) * conf.unsqueeze(0) # (N, N)
    
    # Final Adjacency - FIXED: Weighted Average instead of Sum
    # Topic has weight 1.0, others weighted by joint confidence
    # Normalize by sum of weights to keep A in [0, 1]
    weight_sum = 1.0 + conf_mat + conf_mat + conf_mat + 1e-8  # 1 + 3 * conf_mat
    
    A = (sim_topic + sim_entity * conf_mat + sim_intent * conf_mat + sim_style * conf_mat) / weight_sum
    
    # 5. Sparsify (keep Top-K)
    # Keep self loop?
    A_sparse = torch.zeros_like(A)
    # Top-K
    vals, indices = torch.topk(A, k=min(k+1, n), dim=1)
    for i in range(n):
        A_sparse[i, indices[i]] = vals[i]
        
    # Symmetrize
    A_sym = torch.max(A_sparse, A_sparse.t())
    
    # Row Normalize D^-1/2 A D^-1/2 or simple row norm for GCN
    row_sum = A_sym.sum(dim=1, keepdim=True) + 1e-8
    A_norm = A_sym / row_sum
    
    # Prepare Confidence Tensor for Model Input (N, 4)
    # Topic=1, others=conf
    conf_tensor = torch.stack([torch.ones_like(conf), conf, conf, conf], dim=1)
    
    return A_norm, topic, entity, intent, style, conf_tensor

def contrastive_loss(z, h_dict, confidences):
    """
    Encourage final embedding z to be consistently close to confident view embeddings.
    """
    total_loss = 0
    # Views: topic, entity, intent, style
    # Dict keys map to tensor (Batch, Hidden)
    
    # For each view, minimize distance between z and h_view, weighted by confidence
    # L = sum_v ( confidence_v * MSE(z, h_v) )
    # (Simplified contrastive)
    
    z_norm = F.normalize(z, dim=1)
    
    # Stack views: (N, 4, Hidden)
    # h = torch.stack(list(h_dict.values()), dim=1) # Warning: dict order matters
    views = ['topic', 'entity', 'intent', 'style']
    
    for i, view_name in enumerate(views):
        h_view = h_dict[view_name]
        h_norm = F.normalize(h_view, dim=1)
        
        # Cosine distance-like loss: 1 - cos_sim
        loss = 1 - (z_norm * h_norm).sum(dim=1) # (N,)
        
        # Weight by confidence
        # confidences (N, 4)
        weight = confidences[:, i]
        
        total_loss += (loss * weight).mean()
        
    return total_loss

def train():
    os.makedirs(Config.MODEL_SAVE_PATH, exist_ok=True)
    
    #  Prepare Data
    data = load_data()
    
    # DYNAMIC CONFIG UPDATE START
    # Update Config dimensions based on actual data
    if len(data) > 0:
        Config.FEAT_DIMS["entity"] = data[0]["entity"].shape[0]
        Config.FEAT_DIMS["intent"] = data[0]["intent"].shape[0]
        Config.FEAT_DIMS["style"] = data[0]["style"].shape[0]
        print(f"Updated Feature Dims from Data: {Config.FEAT_DIMS}")
    # DYNAMIC CONFIG UPDATE END
    
    adj, topic, entity, intent, style, confs = build_multiview_adjacency(data, k=Config.K_NEIGHBORS)
    
    # Move to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adj = adj.to(device)
    topic = topic.to(device)
    entity = entity.to(device)
    intent = intent.to(device)
    style = style.to(device)
    confs = confs.to(device)
    
    
    model = MultiViewGraphRetriever(feat_dims=Config.FEAT_DIMS).to(device)
    optimizer = optim.Adam(model.parameters(), lr=Config.LR, weight_decay=Config.WEIGHT_DECAY)
    
    
    target_adj = adj.clone()
    
    for epoch in range(Config.EPOCHS):
        model.train()
        optimizer.zero_grad()
        
        z, h_dict = model(topic, entity, intent, style, adj, confs)
        
        # Loss 1: Reconstruction Loss
        # Reconstruct Adjacency from Z -> Z @ Z.t
        z_norm = z / (z.norm(dim=1, keepdim=True) + 1e-8)
        sim_pred = torch.mm(z_norm, z_norm.t())
        
        # MSE on edges
        loss_recon = F.mse_loss(sim_pred, target_adj)
        
        # Loss 2: Contrastive / Consistency Loss
        loss_con = contrastive_loss(z, h_dict, confs)
        
        loss = loss_recon + Config.CONTRASTIVE_WEIGHT * loss_con
        
        loss.backward()
        optimizer.step()
        
        if (epoch+1) % 20 == 0:
            print(f"Epoch {epoch+1}/{Config.EPOCHS} | Loss: {loss.item():.4f} (Recon: {loss_recon.item():.4f}, Con: {loss_con.item():.4f})")
            
    # Save Model
    # Explicitly print output path for user verification
    save_path_model = os.path.join(Config.MODEL_SAVE_PATH, "graph_retriever.pth")
    torch.save(model.state_dict(), save_path_model)
    
    # Save train embeddings for inference
    model.eval()
    with torch.no_grad():
        z, _ = model(topic, entity, intent, style, adj, confs)
        torch.save(z, os.path.join(Config.MODEL_SAVE_PATH, "train_domain_embeddings.pt"))
        torch.save(data, os.path.join(Config.MODEL_SAVE_PATH, "train_domain_data.pt"))
        
    print(f"Training Complete. Model saved to: {save_path_model}")
    print(f"Source Domain Embeddings saved for inference.")

if __name__ == "__main__":
    train()
