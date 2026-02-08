import torch
import torch.nn as nn
import torch.nn.functional as F
from config import Config

class ViewEncoder(nn.Module):
    """Simple MLP to project specific view features to a common latent space."""
    def __init__(self, input_dim, output_dim):
        super(ViewEncoder, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(output_dim, output_dim)
        )
        
    def forward(self, x):
        return self.net(x)

class GraphLayer(nn.Module):
    """Basic GCN-style Layer."""
    def __init__(self, in_features, out_features, dropout):
        super(GraphLayer, self).__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adj):
        # adj is expected to be row-normalized or symmetrically normalized
        out = self.linear(x)
        out = torch.matmul(adj, out)
        return self.dropout(F.leaky_relu(out))

class MultiViewGraphRetriever(nn.Module):
    def __init__(self, feat_dims=None):
        super(MultiViewGraphRetriever, self).__init__()
        
        # Use provided dims or fallback to Config
        dims = feat_dims if feat_dims else Config.FEAT_DIMS
        
        # 1. Feature Encoders for each View
        self.topic_enc = ViewEncoder(dims["topic"], Config.HIDDEN_DIM)
        self.entity_enc = ViewEncoder(dims["entity"], Config.HIDDEN_DIM)
        self.intent_enc = ViewEncoder(dims["intent"], Config.HIDDEN_DIM)
        self.style_enc = ViewEncoder(dims["style"], Config.HIDDEN_DIM)
        
        # 2. View Attention/Fusion Weights (Learnable)
        # We can also use confidence-based weighting passed during forward
        self.view_query = nn.Parameter(torch.randn(Config.HIDDEN_DIM))
        
        # 3. GNN Backbone
        self.gnn1 = GraphLayer(Config.HIDDEN_DIM, Config.HIDDEN_DIM, Config.DROPOUT)
        self.gnn2 = GraphLayer(Config.HIDDEN_DIM, Config.OUTPUT_DIM, Config.DROPOUT)
        
        # 4. Final Projector (to metric space)
        self.head = nn.Linear(Config.OUTPUT_DIM, Config.OUTPUT_DIM)

    def encode_views(self, topic, entity, intent, style):
        return {
            "topic": self.topic_enc(topic),
            "entity": self.entity_enc(entity),
            "intent": self.intent_enc(intent),
            "style": self.style_enc(style)
        }

    def fuse_views(self, h_dict, confidences=None):
        """
        Fuse multi-view embeddings.
        If confidences is provided (Batch, 4), use it to weight views.
        Otherwise, could use attention.
        """
        # Stack: (Batch, 4, Hidden)
        h_stack = torch.stack([
            h_dict["topic"], 
            h_dict["entity"], 
            h_dict["intent"], 
            h_dict["style"]
        ], dim=1)
        
        if confidences is not None:
            # confidences: (Batch, 4) -> (Batch, 4, 1)
            # Normalize confidences per node
            weights = confidences.unsqueeze(-1)
            # Weighted Sum
            fused = (h_stack * weights).sum(dim=1)
        else:
            # Simple average if no confidence provided
            fused = h_stack.mean(dim=1)
            
        return fused

    def forward(self, topic, entity, intent, style, adj, confidences=None):
        # 1. Encode specific views
        h_dict = self.encode_views(topic, entity, intent, style)
        
        # 2. Fuse based on reliability (confidences)
        x = self.fuse_views(h_dict, confidences)
        
        # 3. Graph Propagation
        x = self.gnn1(x, adj)
        x = self.gnn2(x, adj)
        
        # 4. Final Projection
        z = self.head(x)
        return z, h_dict # Return view embeddings for contrastive loss
