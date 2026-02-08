import sys
import os
import torch
import logging
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Evaluation.config import EvalConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ProjectorAnalysis")

def analyze_projector():
    
    path = os.path.join(EvalConfig.PROJECT_ROOT, "Soft-token", "checkpoints", "multidomain_adapter.bin")
    
    if not os.path.exists(path):
       
        path_alt = os.path.join(EvalConfig.PROJECT_ROOT, "Soft-token", "multidomain_adapter.bin")
        if os.path.exists(path_alt):
            path = path_alt
        else:
            logger.error(f"Adapter file not found: {path}")
            return # Skip if file missing

    logger.info(f"Loading Adapter: {path}")
    state_dict = torch.load(path, map_location="cpu")

    print("Keys found:", state_dict.keys())

    for key, tensor in state_dict.items():
        if "weight" in key:
            print(f"\nAnalyzing Layer: {key}")
            print(f"Shape: {tensor.shape}")
            print(f"Mean: {tensor.mean():.6f}, Std: {tensor.std():.6f}")
            
            # Singular Value Decomposition
            if tensor.dim() == 2:
                try:
                    U, S, V = torch.svd(tensor.float())
                    print(f"Max Singular Value: {S[0]:.4f}")
                    print(f"Min Singular Value: {S[-1]:.4f}")
                    print(f"Condition Number: {S[0]/S[-1]:.4f}")
                    
                    # Effective Rank (Number of SVs > threshold)
                    eff_rank = (S > 1e-4).sum().item()
                    print(f"Effective Rank: {eff_rank} / {min(tensor.shape)}")
                except:
                    pass

if __name__ == "__main__":
    analyze_projector()
