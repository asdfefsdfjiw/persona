import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from transformers.configuration_utils import PretrainedConfig


class MultiDomainEncoderConfig(PretrainedConfig):
    def __init__(
        self,
        feature_dim=256,
        encoder_hidden_dim=512,
        encoder_output_dim=512,
        dropout=0.1,
        num_domains=3,
        num_heads=4,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.feature_dim = feature_dim
        self.encoder_hidden_dim = encoder_hidden_dim
        self.encoder_output_dim = encoder_output_dim
        self.dropout = dropout
        self.num_domains = num_domains
        self.num_heads = num_heads

class MultiDomainAttentionEncoder(nn.Module):
    """
    Multi-Domain Attention Encoder (Ported)
    Input: [Batch, K, 256]
    Output: [Batch, 256] (Based on Stage 1 Config)
    """
    def __init__(self, config):
        super(MultiDomainAttentionEncoder, self).__init__()
        
        # Robust Config Loading with Stage 1 Alignment
        self.feature_dim = getattr(config, 'domain_feature_dim', 256)
        self.hidden_dim = getattr(config, 'domain_hidden_size', 256) 
        self.output_dim = getattr(config, 'domain_output_dim', self.hidden_dim)
        self.dropout = getattr(config, 'domain_dropout', 0.1)
        self.num_domains = getattr(config, 'num_domains', 3)
        self.num_heads = getattr(config, 'domain_num_heads', 4)
        
        print(f"[Encoder Init] Dim={self.hidden_dim}, Heads={self.num_heads}")

        # 1. Feature Projection (Shared MLP)
        self.feature_proj = nn.Sequential(
            nn.Linear(self.feature_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout)
        )
        
        # 2. Attention Mechanism
        self.head_dim = self.hidden_dim // self.num_heads
        assert self.head_dim * self.num_heads == self.hidden_dim, "Hidden dim must be divisible by num_heads"
        
        self.q_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.k_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.v_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        
        # 3. Fusion Layer
        self.fusion_layer = nn.Sequential(
            nn.Linear(self.hidden_dim, self.output_dim),
            nn.LayerNorm(self.output_dim)
        )
        
    def forward(self, domain_features, domain_weights=None):
        # domain_features: [Batch, K, 256]
        batch_size, k, dim = domain_features.shape
        
        # 1. Project
        flat_features = domain_features.view(-1, dim)
        projected_features = self.feature_proj(flat_features) #[B*K, 512]
        projected_features = projected_features.view(batch_size, k, -1) #[B, K, 512]
        
        # 2. Attention
        # Query: Index 0 (Target)
        query_input = projected_features[:, 0:1, :] #[B, 1, 512]
        key_input = projected_features             #[B, K, 512]
        value_input = projected_features           #[B, K, 512]
        
        Q = self.q_proj(query_input)
        K = self.k_proj(key_input)
        V = self.v_proj(value_input)
        
        # Split Heads [B, H, Seq, D]
        Q = Q.view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, k, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, k, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled Dot Product
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5) #[B, H, 1, K]
        
        # Basic attention
        attn_weights = F.softmax(scores, dim=-1)
        
        context = torch.matmul(attn_weights, V) #[B, H, 1, D]
        context = context.transpose(1, 2).contiguous().view(batch_size, 1, self.hidden_dim) #[B, 1, 512]
        
        # 3. Fusion
        output = self.fusion_layer(context.squeeze(1)) #[B, 512]
        return output


class SoftTokenManager(nn.Module):
    """
    Manages Soft Token Injection for Meta-LoRA.
    Uses the trained MultiDomainAttentionEncoder to generate tokens.
    """
    def __init__(self, config, llama_embed_dim=4096):
        super().__init__()
        self.config = config
        self.device = config.device
        
        self.domain_soft_token_enabled = config.use_domain_soft_token
        
        # Logic for "Simulating Unknown Domain" (Task 3 Fix)
        # If True, we verify neighbors do NOT include the target domain itself.
        # This forces the model to synthesize the domain vector from neighbors.
        self.simulate_unknown_domain = True 

        self.encoder = None
        self.projector = None
        self.raw_domain_embs = None
        self.domain_map = {}
        self.all_domains_list = []

        if self.domain_soft_token_enabled:
            self._load_resources(llama_embed_dim)

    def _load_resources(self, llama_embed_dim):
        print(f"[SoftTokenManager] Loading resources...")
        
        # 1. Load Domain Embeddings (New Format .pt)
        try:
            if os.path.exists(self.config.domain_emb_path):
                data_dict = torch.load(self.config.domain_emb_path, map_location='cpu')
                # Check for new format keys
                if 'z' in data_dict and 'domains' in data_dict:
                    self.raw_domain_embs = data_dict['z'].float().to(self.device)   # [20, 256]
                    self.all_domains_list = data_dict['domains']                    # List[str]
                    print(f"✓ Loaded new domain embeddings (Paper Ver): {self.raw_domain_embs.shape}")
                elif 'embeddings' in data_dict:
                     # Old format fallback
                    self.raw_domain_embs = data_dict['embeddings'].float().to(self.device)
                    # Use hardcoded list if domains not in dict
                    self.all_domains_list = [
                        'Animal', 'Art', 'Book', 'Car', 'Cooking_and_Baking', 
                        'Electronics', 'Environment', 'Family', 'Fashion', 'Fitness', 
                        'Forms_of_Living', 'Game', 'Major', 'Movie', 'Religion', 
                        'Self-improvement', 'Social_Media', 'Sports', 'Technology', 'Travel'
                    ]
                    print(f"⚠ Loaded OLD domain embeddings: {self.raw_domain_embs.shape}")
                else:
                    raise ValueError("Unknown keys in domain PT file")
                    
                self.domain_map = {name: i for i, name in enumerate(self.all_domains_list)}
                
            else:
                print(f"Warning: Domain Embeddings path {self.config.domain_emb_path} not found.")
                self.raw_domain_embs = torch.randn(20, 256).to(self.device)
                self.all_domains_list = []
                self.domain_map = {}
        except Exception as e:
            print(f"Error loading domain embeddings: {e}")
            self.raw_domain_embs = torch.randn(20, 256).to(self.device)
            self.all_domains_list = []
            self.domain_map = {}
            

        try:
            self.encoder = MultiDomainAttentionEncoder(self.config).to(self.device)
            

            self.projector = nn.Linear(self.encoder.output_dim, llama_embed_dim).to(self.device) 
            print(f"✓ Encoder and Projector initialized (output_dim={self.encoder.output_dim})")
        except Exception as e:
            print(f"Error initializing encoder/projector: {e}")

            self.encoder = nn.Identity()
            self.projector = nn.Linear(256, llama_embed_dim).to(self.device) 
        
        #  Load Weights (multidomain_adapter.bin)
        adapter_path = os.path.join(self.config.adapter_model_path, "multidomain_adapter.bin")
        if os.path.exists(adapter_path):
            try:
                state_dict = torch.load(adapter_path, map_location='cpu')
                
                # Separate encoder and projector weights
                encoder_dict = {}
                projector_dict = {}
                
                # [FIX] Handle Nested Checkpoint Structure (detected via debug)
                if 'domain_encoder' in state_dict and isinstance(state_dict['domain_encoder'], dict):
                    print("✓ Detected Nested Checkpoint Structure (keys: domain_encoder, domain_projector)")
                    encoder_dict = state_dict['domain_encoder']
                    projector_dict = state_dict.get('domain_projector', {})
                else:
                    # Handle Flat structure
                    for k, v in state_dict.items():
                        if k.startswith('domain_encoder.'):
                            encoder_dict[k.replace('domain_encoder.', '')] = v
                        elif k.startswith('domain_projector.'):
                            projector_dict[k.replace('domain_projector.', '')] = v
                        elif k.startswith('encoder.'):
                            encoder_dict[k.replace('encoder.', '')] = v
                        elif k.startswith('projector.'):
                            projector_dict[k.replace('projector.', '')] = v
                dimension_mismatch = False
                if len(projector_dict) > 0 and 'weight' in projector_dict:
                    ckpt_output_dim = projector_dict['weight'].shape[0]
                    current_output_dim = self.projector.weight.shape[0]
                    if ckpt_output_dim != current_output_dim:
                        print(f"⚠️  Dimension mismatch detected!")
                        print(f"   Checkpoint projector: {ckpt_output_dim}D (trained for Llama-3-8B)")
                        print(f"   Current model needs: {current_output_dim}D (Qwen2.5-7B)")
                        print(f"   Disabling soft token to avoid errors.")
                        dimension_mismatch = True
                
                if dimension_mismatch:
                    self.domain_soft_token_enabled = False
                    self.encoder = None
                    self.projector = None
                    print("✗ Soft token disabled due to dimension mismatch.")
                else:
                    # Load
                    if len(encoder_dict) > 0:
                        self.encoder.load_state_dict(encoder_dict, strict=False)
                    if len(projector_dict) > 0:
                        self.projector.load_state_dict(projector_dict, strict=True)
                    else:
                        print(f"Warning: No projector weights found! Keys in ckpt: {list(state_dict.keys())[:5]}")
                    print("✓ Adapter weights loaded successfully.")
            except Exception as e:
                print(f"Error loading adapter weights: {e}")
                print("✗ Disabling soft token due to loading error.")
                self.domain_soft_token_enabled = False
                self.encoder = None
                self.projector = None
        else:
            print(f"Warning: Adapter weights {adapter_path} not found. Using random init.")
            
        self.encoder.eval()
        self.projector.eval()

    def get_neighbors(self, target_idx, k=3):
        """
        Retrieves Top-K neighbors.
        If simulate_unknown_domain is True, ensures neighbors do NOT include target_idx.
        Returns indices and their similarities
        """
        target_vec = self.raw_domain_embs[target_idx].unsqueeze(0) # [1, 256]
        all_vecs = self.raw_domain_embs # [20, 256]
        
        sims = F.cosine_similarity(target_vec, all_vecs) # [20]
        
        if self.simulate_unknown_domain:
            # Mask self so we don't retrieve the domain itself as a neighbor
            sims[target_idx] = -9999.0
            
        vals, indices = torch.topk(sims, k=k)
        return indices, vals

    def get_domain_soft_token(self, current_domain_name, return_info=False):
        """
        Generates the Soft Token for the given domain.
        Input: Domain Name
        Output: [1, 1, 4096] (or tuple if return_info=True)
        """
        info = {
            "domain": current_domain_name,
            "target_reconstructed": False,
            "neighbors": [],
            "strategy": "normal"
        }
        
        if not self.domain_soft_token_enabled:
            return (None, info) if return_info else None
        if self.encoder is None or self.projector is None or self.raw_domain_embs is None:
            print(f"Warning: Soft token components not initialized. Returning None.")
            return (None, info) if return_info else None
            
        if current_domain_name not in self.domain_map:
            # Fallback: Use Mean of all embeddings as "Unknown Target"
            # And random neighbors
            target_vec = self.raw_domain_embs.mean(0).unsqueeze(0) # [1, 256]
            sims = F.cosine_similarity(target_vec, self.raw_domain_embs)
            neighbor_vals, neighbor_indices = torch.topk(sims, k=self.config.domain_top_k)
            info['strategy'] = 'fallback_mean_unknown'
        else:
            target_idx = self.domain_map[current_domain_name]
            target_vec = self.raw_domain_embs[target_idx].unsqueeze(0) # [1, 256]
            
            # Get Neighbors
            # We strictly stick to "Top K" logic.
            # If simulate_unknown_domain=True, these are K neighbors excluding self.
            k = self.config.domain_top_k
            neighbor_indices, neighbor_vals = self.get_neighbors(target_idx, k=k) 
            info['strategy'] = 'simulated_unknown' if self.simulate_unknown_domain else 'self_included'

        # Construct Input Tensor [1, K, 256]
        input_vectors = []
        input_vectors.append(target_vec) # Index 0: Target (Query)
        
        # Fill remaining (K-1) slots with neighbors
        needed = self.config.domain_top_k - 1
        
        valid_neighbors_count = 0
        
        # [Upgrade] Dynamic K Strategy
        threshold = getattr(self.config, 'domain_threshold', 0.55)
        
        # 3. Filter neighbors by threshold
        valid_neighbors = []
        for i in range(min(len(neighbor_indices), needed)):
            idx = neighbor_indices[i].item()
            score = neighbor_vals[i].item()
            
            # Strict Threshold Check
            if score < threshold: continue
            
            neighbor_name = self.all_domains_list[idx] if idx < len(self.all_domains_list) else str(idx)
            input_vectors.append(self.raw_domain_embs[idx].unsqueeze(0))
            valid_neighbors_count += 1
            
            info['neighbors'].append({
                "name": neighbor_name,
                "similarity": score,
                "vector_idx": idx
            })
             
        # [Fallback] If no neighbors found?
        if valid_neighbors_count == 0:
            info["strategy"] = "isolated_fallback"
            # Strategy: Pad with Mean Vector (Neutral)
            pass 
        
        # 4. Pad the rest with Mean Vector (to maintain fixed tensor size [1, K, D])
        mean_vec = self.raw_domain_embs.mean(0).unsqueeze(0)
        
        while len(input_vectors) < self.config.domain_top_k:
             input_vectors.append(mean_vec)
             info['neighbors'].append({"name": "PAD_MEAN", "similarity": 0.0})

        # Stack
        input_tensor = torch.cat(input_vectors, dim=0).unsqueeze(0) # [1, K, 256]

        try:
            with torch.no_grad():
                fused = self.encoder(input_tensor) # [1, 512]
                token = self.projector(fused)      # [1, 4096]
                
            res = token.unsqueeze(1) # [1, 1, 4096]
            
            res = res.float()
            
            if return_info:
                return res, info
            return res
            
        except Exception as e:
            print(f"Error generating soft token for {current_domain_name}: {e}")
            if return_info:
                return None, info
            return None