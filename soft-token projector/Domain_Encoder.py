
import torch
import torch.nn as nn
from transformers.configuration_utils import PretrainedConfig


class DomainFeatureEncoder(nn.Module):

    def __init__(self, args):
        super(DomainFeatureEncoder, self).__init__()
        self.config = PretrainedConfig()
        
        self.feature_dim = args.feature_dim  # 37
        self.hidden_dim = args.encoder_hidden_dim  # 512
        self.output_dim = args.encoder_output_dim  # 512
        self.dropout = args.dropout  # 0.1

        if args.encoder_type == "simple_mlp":
            self.encoder = nn.Sequential(
                nn.Linear(self.feature_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden_dim, self.output_dim),
                nn.LayerNorm(self.output_dim),
            )

        elif args.encoder_type == "grouped":
            self.entity_density_enc = nn.Linear(1, 64)
            self.entity_dist_enc = nn.Linear(15, 128)
            self.intent_dist_enc = nn.Linear(15, 128)
            self.personalization_enc = nn.Linear(6, 128)

            self.fusion = nn.Sequential(
                nn.Linear(64 + 128 * 3, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden_dim, self.output_dim),
                nn.LayerNorm(self.output_dim),
            )

        elif args.encoder_type == "deep_mlp":
            self.encoder = nn.Sequential(
                nn.Linear(self.feature_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                
                nn.Linear(self.hidden_dim, self.output_dim),
                nn.LayerNorm(self.output_dim),
            )
        
        self.encoder_type = args.encoder_type
        
    def forward(self, domain_features):
        """
        Args:
            domain_features: [batch_size, 37] 或 [batch_size, 1, 37]
        Returns:
            embeddings: [batch_size, output_dim]
        """
        if domain_features.dim() == 3:
            domain_features = domain_features.squeeze(1)
        
        if self.encoder_type == "grouped":
            entity_density = domain_features[:, 0:1]  # [B, 1]
            entity_dist = domain_features[:, 1:16]    # [B, 15]
            intent_dist = domain_features[:, 16:31]   # [B, 15]
            personalization = domain_features[:, 31:37]  # [B, 6]
            
            ed_emb = self.entity_density_enc(entity_density)
            ent_emb = self.entity_dist_enc(entity_dist)
            int_emb = self.intent_dist_enc(intent_dist)
            per_emb = self.personalization_enc(personalization)

            combined = torch.cat([ed_emb, ent_emb, int_emb, per_emb], dim=-1)
            embeddings = self.fusion(combined)
        else:
            embeddings = self.encoder(domain_features)
        
        return embeddings


def parse_domain_encoder_args():
    import argparse
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--feature_dim', type=int, default=37)
    parser.add_argument('--encoder_type', type=str, default='simple_mlp',
                       choices=['simple_mlp', 'grouped', 'deep_mlp'])
    parser.add_argument('--encoder_hidden_dim', type=int, default=512)
    parser.add_argument('--encoder_output_dim', type=int, default=512)
    parser.add_argument('--dropout', type=float, default=0.1)
    
    args, _ = parser.parse_known_args()
    return args


if __name__ == "__main__":

    args = parse_domain_encoder_args()
    model = DomainFeatureEncoder(args)

    art_features = torch.tensor([[
        147.0,  
        0.109, 0.024, 0.37, 0.024, 0.0, 0.037, 0.049, 0.0, 0.046, 0.012, 0.171, 0.073, 0.0, 0.012, 0.110,  # 实体分布
        0.00, 0.02, 0.57, 0.02, 0.02, 0.01, 0.02, 0.16, 0.00, 0.01, 0.01, 0.01, 0.01, 0.02, 0.12,  # 意图分布
        0.90, 0.85, 0.016, 0.790, 0.016, 0.343 
    ]])
    
    output = model(art_features)
    print(f"Input shape: {art_features.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output sample: {output[0, :5]}")
