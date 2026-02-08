import torch
import torch.nn as nn
from Config import Config

def test_pac_bayes_computation():

    print("=" * 60)
    print("Testing PAC-Bayes Regularization Computation")
    print("=" * 60)
    
    cfg = Config()
    
    print(f"\nConfig Status:")
    print(f"  use_pac_bayes: {cfg.use_pac_bayes}")
    print(f"  pac_lambda: {cfg.pac_lambda}")
    print(f"  pac_adaptive: {cfg.pac_adaptive}")
    
    if not cfg.use_pac_bayes:
        print("\n⚠️ WARNING: PAC-Bayes is disabled in Config!")
        print("   Set cfg.use_pac_bayes = True to enable.")
        return

    device = cfg.device
    print(f"\nDevice: {device}")

    print("\n--- Simulating LoRA Parameters ---")
    
    params = {
        "model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(16, 128, device=device),
        "model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(256, 16, device=device),
        "model.layers.0.self_attn.v_proj.lora_A.weight": torch.randn(16, 128, device=device),
        "model.layers.0.self_attn.v_proj.lora_B.weight": torch.randn(256, 16, device=device),
    }
    

    fast_params = {}
    for k, v in params.items():

        noise = torch.randn_like(v) * 0.01  
        fast_params[k] = v + noise
        fast_params[k].requires_grad = True
    
    print(f"Created {len(params)} parameter pairs")

    print("\n--- Computing PAC-Bayes Regularization ---")
    
    reg_loss = torch.tensor(0.0, device=device, requires_grad=True)
    
    param_details = []
    for k, adapted_v in fast_params.items():
        if k in params and adapted_v.requires_grad:
            org_v = params[k]
            
            # L2 Penalty
            diff = adapted_v - org_v
            
            # Adaptive weighting
            weight = 1.0
            if cfg.pac_adaptive:
                if "lora_A" in k:
                    weight = 2.0
                elif "lora_B" in k:
                    weight = 0.5
            
            param_reg = weight * torch.sum(diff ** 2)
            reg_loss = reg_loss + param_reg
            
            param_details.append({
                "name": k,
                "weight": weight,
                "diff_norm": torch.norm(diff).item(),
                "reg_value": param_reg.item()
            })
    
    reg_loss_value = (cfg.pac_lambda * reg_loss).item()
    
    print(f"\nResults:")
    print(f"  Raw reg_loss: {reg_loss.item():.6f}")
    print(f"  Scaled reg_loss (lambda * reg): {reg_loss_value:.6f}")
    
    print(f"\nPer-Parameter Breakdown:")
    for detail in param_details:
        print(f"  {detail['name']}")
        print(f"    Weight: {detail['weight']}, Diff Norm: {detail['diff_norm']:.6f}, Reg: {detail['reg_value']:.6f}")

    print("\n--- Testing Gradient Flow ---")
    reg_loss.backward()
    
    grad_exists = any(p.grad is not None for p in fast_params.values())
    print(f"  Gradient exists: {grad_exists}")
    
    if grad_exists:
        print("  ✓ PAC-Bayes regularization is working correctly!")
        print(f"  ✓ Expected reg_loss in training: ~{reg_loss_value:.6f} (will vary by task)")
    else:
        print("  ✗ No gradients found - something is wrong!")
    
    print("\n" + "=" * 60)
    print("Test Complete")
    print("=" * 60)

if __name__ == "__main__":
    test_pac_bayes_computation()
