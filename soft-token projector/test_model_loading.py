#!/usr/bin/env python3

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import torch
from transformers import LlamaForCausalLM
from Domain_Llama import DomainLlamaForCausalLM, DomainLlamaConfig

def test_model_loading(model_path):
  

    try:
        base_model = LlamaForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="cpu",  
            low_cpu_mem_usage=True, 
        )
        print(f"to cpu success: {sum(p.numel() for p in base_model.parameters()):,}")
    except Exception as e:
        print(f" fail: {e}")
        return False

    try:
        config = DomainLlamaConfig.from_pretrained(model_path)
        config.torch_dtype = torch.float16
        config.domain_hidden_size = 512

        model = DomainLlamaForCausalLM(config)

        print("loading...")
        model.load_state_dict(base_model.state_dict(), strict=False)
        model.to(dtype=torch.float16)
        
  
        del base_model
        torch.cuda.empty_cache()

        
    except Exception as e:

        import traceback
        traceback.print_exc()
        return False

    try:
        if torch.cuda.is_available():
            model = model.cuda()
    except Exception as e:
        print(f"to GPU fail: {e}")
        return False
    

    try:
        model.get_model().initialize_domain_modules(
            domain_encoder_name="DomainFeatureEncoder",
            pretrain_domain_projector=None,
            fsdp=None
        )

        encoder = model.get_domain_encoder()
        if encoder is not None:
            encoder_params = sum(p.numel() for p in encoder.parameters())

        projector = model.get_model().domain_projector
        projector_params = sum(p.numel() for p in projector.parameters())
        
        
        total_adapter_params = encoder_params + projector_params
        
        
    except Exception as e:
        print(f" initial fail: {e}")
        import traceback
        traceback.print_exc()
        return False

    try:
        model.requires_grad_(False)

        for p in model.get_model().domain_encoder.parameters():
            p.requires_grad = True
        for p in model.get_model().domain_projector.parameters():
            p.requires_grad = True
        
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)

        
    except Exception as e:
        print(f"fail: {e}")
        return False

    try:
        import pickle
        import numpy as np
        
        batch_size = 2
        seq_len = 10
        
        device = next(model.parameters()).device
        input_ids = torch.randint(0, 32000, (batch_size, seq_len)).to(device)
        attention_mask = torch.ones_like(input_ids)

        domain_features = torch.randn(batch_size, 37, dtype=torch.float32).to(device)

        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                domain_features=domain_features,
            )


        
    except Exception as e:
        print(f" forward fail: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == "__main__":
    model_path = "/data/llama3-8b-instruct"
    
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
    
    print(f"path: {model_path}")
    
    success = test_model_loading(model_path)
    
    if not success:
        sys.exit(1)
