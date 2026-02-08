import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.configuration_utils import PretrainedConfig

class MultiDomainAttentionEncoder(nn.Module):

    def __init__(self, config):
        super(MultiDomainAttentionEncoder, self).__init__()
        
        if isinstance(config, MultiDomainEncoderConfig):
            encoder_config = config
        else:
            encoder_config = MultiDomainEncoderConfig(
                feature_dim=getattr(config, 'domain_feature_dim', 256), 
                encoder_hidden_dim=getattr(config, 'domain_hidden_size', 512),
                encoder_output_dim=getattr(config, 'domain_hidden_size', 512),
                dropout=getattr(config, 'domain_dropout', 0.1),
                num_domains=getattr(config, 'num_domains', 3),
                num_heads=getattr(config, 'domain_num_heads', 4),
                num_soft_tokens=getattr(config, 'num_soft_tokens', 1)
            )
        
        self.config = PretrainedConfig()
        self.feature_dim = encoder_config.feature_dim
        self.hidden_dim = encoder_config.encoder_hidden_dim
        self.output_dim = encoder_config.encoder_output_dim
        self.dropout = encoder_config.dropout
        self.num_domains = encoder_config.num_domains
        self.num_soft_tokens = encoder_config.num_soft_tokens
        num_heads = encoder_config.num_heads
        
    
        self.feature_proj = nn.Sequential(
            nn.Linear(self.feature_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout)
        )
        
        self.num_heads = num_heads
        self.head_dim = self.hidden_dim // num_heads
        assert self.head_dim * num_heads == self.hidden_dim, "Hidden dim must be divisible by num_heads"
        
        self.q_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.k_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.v_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.out_proj = nn.Linear(self.hidden_dim, self.hidden_dim)

        self.fusion_layer = nn.Sequential(
            nn.Linear(self.hidden_dim, self.output_dim),
            nn.LayerNorm(self.output_dim)
        )

        if self.num_soft_tokens > 1:
            self.token_queries = nn.Parameter(torch.randn(self.num_soft_tokens, self.output_dim))
            self.token_attention = nn.MultiheadAttention(
                embed_dim=self.output_dim,
                num_heads=num_heads,
                dropout=self.dropout,
                batch_first=True
            )
            self.token_ffn = nn.Sequential(
                nn.Linear(self.output_dim, self.output_dim * 2),
                nn.GELU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.output_dim * 2, self.output_dim),
                nn.LayerNorm(self.output_dim)
            )
        
    def forward(self, domain_features, domain_weights=None):
        """
        Args:
            domain_features: [Batch, K, 256] 
        """
        if torch.isnan(domain_features).any():
            print(f"[Encoder Debug] Input domain_features contains NaN!")
        

        batch_size, k, dim = domain_features.shape
        flat_features = domain_features.view(-1, dim)
        projected_features = self.feature_proj(flat_features)
        projected_features = projected_features.view(batch_size, k, -1)
        
        if torch.isnan(projected_features).any():
            print(f"[Encoder Debug] projected_features contains NaN!")
            
        query_input = projected_features[:, 0:1, :]
        key_input = value_input = projected_features
        
        # Projections
        Q = self.q_proj(query_input)  # [B, 1, 512]
        K = self.k_proj(key_input)    # [B, K, 512]
        V = self.v_proj(value_input)  # [B, K, 512]
        
        # Reshape for multi-head: [B, Heads, Seq, HeadDim]
        Q = Q.view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2) # [B, H, 1, D]
        K = K.view(batch_size, k, self.num_heads, self.head_dim).transpose(1, 2) # [B, H, K, D]
        V = V.view(batch_size, k, self.num_heads, self.head_dim).transpose(1, 2) # [B, H, K, D]
        

        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        
        scores = scores - scores.max(dim=-1, keepdim=True)[0]
        
        attn_weights = torch.softmax(scores, dim=-1)
        
        # Output: [B, H, 1, D]
        attn_output = torch.matmul(attn_weights, V)
        
        # Reshape back: [B, 1, 512]
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, 1, self.hidden_dim)
        attn_output = self.out_proj(attn_output)
        
        if torch.isnan(attn_output).any():
            print(f"[Encoder Debug] attn_output contains NaN!")
        
        if domain_weights is not None:
            # domain_weights: [B, K] -> [B, K, 1]
            weights = domain_weights.unsqueeze(-1).to(projected_features.device)
            

            sum_weights = torch.sum(weights, dim=1) + 1e-9
            weighted_avg = torch.sum(projected_features * weights, dim=1) / sum_weights
            
            if torch.isnan(weighted_avg).any():
                print(f"[Encoder Debug] weighted_avg contains NaN!")
            
            fused_vector = attn_output.squeeze(1) + weighted_avg
        else:
            fused_vector = attn_output.squeeze(1)
            
        output = self.fusion_layer(fused_vector)  # [B, 512]
        
        if torch.isnan(output).any():
            print(f"[Encoder Debug] Final output contains NaN!")
        
        # 6. Multi-Token Generation (if num_soft_tokens > 1)
        if self.num_soft_tokens > 1:
            # Expand queries for batch: [B, N, 512]
            batch_queries = self.token_queries.unsqueeze(0).expand(batch_size, -1, -1)
            
            # Use fused vector as Key & Value: [B, 1, 512]
            kv = output.unsqueeze(1)
            
            # Cross-attention: Queries attend to the fused representation
            token_embeds, _ = self.token_attention(
                query=batch_queries,
                key=kv,
                value=kv
            )  # [B, N, 512]
            
            # Residual & FFN for each token
            token_embeds = batch_queries + token_embeds
            token_embeds = token_embeds + self.token_ffn(token_embeds)
            
            return token_embeds  # [B, N, 512]
        else:
            return output  # [B, 512]

class MultiDomainEncoderConfig:
    """Encoder配置类（避免从命令行parse参数）"""
    def __init__(
        self,
        feature_dim=256,   # V2 Update: GNN Embeddings are 256-dim
        encoder_hidden_dim=512,
        encoder_output_dim=512,
        dropout=0.1,
        num_domains=3,
        num_heads=4,
        num_soft_tokens=1  # NEW: Number of soft tokens to generate
    ):
        self.feature_dim = feature_dim
        self.encoder_hidden_dim = encoder_hidden_dim
        self.encoder_output_dim = encoder_output_dim
        self.dropout = dropout
        self.num_domains = num_domains
        self.num_heads = num_heads
        self.num_soft_tokens = num_soft_tokens
