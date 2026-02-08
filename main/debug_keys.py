import torch
import os

path = "Soft-token/checkpoints/multidomain_adapter_stage1_llama_v3/multidomain_adapter.bin"
if os.path.exists(path):
    try:
        sd = torch.load(path, map_location='cpu')
        print("Keys found in checkpoint:")
        for k in list(sd.keys())[:20]:
            print(f"  {k}")
    except Exception as e:
        print(f"Error loading: {e}")
else:
    print(f"File not found: {path}")
