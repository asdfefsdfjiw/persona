#!/usr/bin/env python3

import sys
import os
import torch

qwen_dir = os.path.join(os.path.dirname(__file__), "meta-lora-qwen")
sys.path.insert(0, qwen_dir)

from Config4qwen import Config
from SoftTokenManager4qwen import SoftTokenManager

cfg = Config()
print(f"\n[1] Config loaded")
print(f"    use_domain_soft_token: {cfg.use_domain_soft_token}")
print(f"    adapter_model_path: {cfg.adapter_model_path}")

print(f"\n[2] Test Scenario 1: Llama-3-8B (4096D)")
print(f"    Creating SoftTokenManager with llama_embed_dim=4096...")
try:
    mgr_llama = SoftTokenManager(cfg, llama_embed_dim=4096)
    print(f"    ✓ Created successfully")
    print(f"    - domain_soft_token_enabled: {mgr_llama.domain_soft_token_enabled}")
    print(f"    - encoder: {type(mgr_llama.encoder)}")
    print(f"    - projector: {type(mgr_llama.projector)}")
    
    if mgr_llama.domain_soft_token_enabled:
        print(f"    ✓ Soft token is ENABLED (checkpoint loaded successfully)")
    else:
        print(f"    ⚠️  Soft token is DISABLED (checkpoint loading failed or disabled in config)")
except Exception as e:
    print(f"    ✗ Failed: {e}")

print(f"\n[3] Test Scenario 2: Qwen2.5-7B (3584D)")
print(f"    Creating SoftTokenManager with llama_embed_dim=3584...")
try:
    mgr_qwen = SoftTokenManager(cfg, llama_embed_dim=3584)
    print(f"    ✓ Created successfully")
    print(f"    - domain_soft_token_enabled: {mgr_qwen.domain_soft_token_enabled}")
    print(f"    - encoder: {mgr_qwen.encoder}")
    print(f"    - projector: {mgr_qwen.projector}")
    
    if mgr_qwen.domain_soft_token_enabled:
        print(f"    ⚠️  Soft token is ENABLED - this may cause issues if checkpoint is 4096D!")
    else:
        print(f"    ✓ Soft token is DISABLED (correct behavior for dimension mismatch)")

    print(f"\n[4] Testing get_domain_soft_token call...")
    result = mgr_qwen.get_domain_soft_token("Car", return_info=True)
    
    if result is None:
        print(f"    ✗ Returned None (should be tuple)")
    elif isinstance(result, tuple):
        soft_token, info = result
        print(f"    ✓ Returned tuple: ({type(soft_token)}, {type(info)})")
        print(f"    - soft_token: {soft_token}")
        print(f"    - info keys: {list(info.keys())}")
    else:
        print(f"    ✗ Returned unexpected type: {type(result)}")
        
except Exception as e:
    print(f"    ✗ Failed: {e}")
    import traceback
    traceback.print_exc()

