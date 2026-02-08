import os
import sys
import torch
import transformers
from transformers import AutoTokenizer
import argparse


sys.path.append(os.path.dirname(__file__))
from MultiDomain_Llama import MultiDomainLlamaForCausalLM, MultiDomainLlamaConfig
from MultiDomain_Llama import DEFAULT_DOMAIN_START_TOKEN, DEFAULT_DOMAIN_TOKEN, DEFAULT_DOMAIN_END_TOKEN

def load_v2_model(base_model_path, adapter_path, device):
    print(f"Loading base model from {base_model_path}...")

    config = MultiDomainLlamaConfig.from_pretrained(base_model_path)
    config.domain_hidden_size = 256
    config.num_domains = 3     

    model = MultiDomainLlamaForCausalLM.from_pretrained(
        base_model_path,
        config=config,
        torch_dtype=torch.float16,
        device_map={"": device}
    )

    print(f"Loading adapter weights from {adapter_path}...")
    adapter_state = torch.load(adapter_path, map_location=device)
    

    model_state = model.get_model().state_dict()
    new_state = {}
    for k, v in adapter_state.items():

        if k in model_state:
            new_state[k] = v

    try:

        current_model = model.get_model()
        current_model.domain_encoder.load_state_dict(adapter_state['domain_encoder'])
        current_model.domain_projector.load_state_dict(adapter_state['domain_projector'])
        print("✓ Successfully loaded Domain Encoder & Projector weights.")
    except Exception as e:
        print(f"Standard loading failed, trying strict=False on full model: {e}")

        model.load_state_dict(adapter_state, strict=False)

    model.eval()
    return model

class FeatureManager:

    def __init__(self, pt_path, device):
        print(f"Loading features from {pt_path}...")
        data = torch.load(pt_path, map_location='cpu')
        self.embeddings = data['embeddings'].to(device) # [20, 256]
        self.names = data['domain_names']
        self.name2idx = {n: i for i, n in enumerate(self.names)}
        self.device = device
        
    def get_k_neighbors(self, domain_name, k=3):
        idx = self.name2idx.get(domain_name, 0)
        target_vec = self.embeddings[idx].unsqueeze(0)
        
        # Cosine Sim
        sims = torch.nn.functional.cosine_similarity(target_vec, self.embeddings)
        topk = torch.topk(sims, k=min(k, len(self.names)))
        
        feats = []
        weights = []
        

        feats.append(self.embeddings[idx])
        weights.append(1.0)
        
        count = 1
        for val, n_idx in zip(topk.values, topk.indices):
            if count >= k: break
            if n_idx.item() == idx: continue
            feats.append(self.embeddings[n_idx])
            weights.append(val.item())
            count += 1
            
        return torch.stack(feats).unsqueeze(0), torch.tensor(weights).unsqueeze(0).to(self.device) # Add batch dim

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", default="meta-llama/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--adapter_path", required=True, help="Path to multidomain_adapter.bin") 
    parser.add_argument("--feature_path", default="domain_personalization/Graph/domain_embeddings_256.pt")
    parser.add_argument("--domain", default="Game")
    parser.add_argument("--question", required=True, help="Input question")
    args = parser.parse_args()

    device = "npu:0" if torch.npu.is_available() else "cuda:0"
    
    
    model = load_v2_model(args.base_model, args.adapter_path, device)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    
    # Initialize Domain Tokens
    model.initialize_domain_tokenizer(tokenizer, device, tune_domain_adapter=False)
    
    # Load Features
    fm = FeatureManager(args.feature_path, device)
    
    print("\n" + "="*50)
    print(f"Domain Adaptation Comparison")
    print(f"Target Domain: {args.domain}")
    print(f"Question: {args.question}")
    print("="*50)

    # --- 1. Base Model Response (No Domain Injection) ---
    print("\n[1] Base Model Response (No Domain Token):")
    base_prompt = (
        f"Answer the following question.\n"
        f"Query: {args.question}\n"
    )
    base_input = f"<|start_header_id|>user<|end_header_id|>\n\n{base_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    base_inputs = tokenizer(base_input, return_tensors="pt").to(device)
    

    dummy_feats = torch.zeros(1, 1, 256).to(device) # Shape match but unused
    dummy_weights = torch.ones(1, 1).to(device)
    
    with torch.no_grad():
        output_ids = model.generate(
            **base_inputs,
            domain_features=dummy_feats,
            domain_weights=dummy_weights,
            max_new_tokens=256,
            temperature=0.7,
            top_p=0.9,
            do_sample=True
        )
    resp_base = tokenizer.decode(output_ids[0][base_inputs.input_ids.shape[1]:], skip_special_tokens=True)
    print(f">> {resp_base}")

    # --- 2. Target Domain Response ---
    print(f"\n[2] Adapted Response (Domain: {args.domain}):")
    # Prompt with Special Token
    domain_prompt = (
        f"Analyze the linguistic style, intent patterns, and entity distributions encoded in the special token "
        f"to generate a response tailored to the {args.domain} domain.\n"
        f"Query: {args.question}\n"
        f"Context: {DEFAULT_DOMAIN_START_TOKEN}{DEFAULT_DOMAIN_TOKEN}{DEFAULT_DOMAIN_END_TOKEN}"
    )
    domain_input = f"<|start_header_id|>user<|end_header_id|>\n\n{domain_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    domain_inputs = tokenizer(domain_input, return_tensors="pt").to(device)
    
    # Get Features
    feats, weights = fm.get_k_neighbors(args.domain, k=3)
    
    with torch.no_grad():
        output_ids = model.generate(
            **domain_inputs,
            domain_features=feats,
            domain_weights=weights,
            max_new_tokens=256,
            temperature=0.7,
            top_p=0.9,
            do_sample=True
        )
    resp_domain = tokenizer.decode(output_ids[0][domain_inputs.input_ids.shape[1]:], skip_special_tokens=True)
    print(f">> {resp_domain}")

    # --- 3. Contrastive Domain Response (Least Similar) ---
    # Find least similar domain
    target_idx = fm.name2idx.get(args.domain, 0)
    target_vec = fm.embeddings[target_idx].unsqueeze(0)
    sims = torch.nn.functional.cosine_similarity(target_vec, fm.embeddings) # [20]
    
    # Find argmin
    min_sim_val, min_sim_idx = torch.min(sims, dim=0)
    contrast_domain = fm.names[min_sim_idx.item()]
    
    print(f"\n[3] Contrastive Response (Least Similar Domain: {contrast_domain}, Sim: {min_sim_val:.3f}):")
    
    # Use the SAME prompt text structure, but inject DIFFERENT domain features
    # NOTE: We keep the prompt text saying "tailored to the {args.domain}"? 
    # Or should we be honest and say "tailored to {contrast_domain}"?
    # To test pure injection capability, we should probably keep the prompt text fixed 
    # and ONLY change the vector to see if the vector overrides the text instruction.
    # However, standard usage would be to update the text too.
    # Let's update the text to match the injected domain context for fair generation.
    
    contrast_prompt = (
        f"Analyze the linguistic style, intent patterns, and entity distributions encoded in the special token "
        f"to generate a response tailored to the {contrast_domain} domain.\n"
        f"Query: {args.question}\n"
        f"Context: {DEFAULT_DOMAIN_START_TOKEN}{DEFAULT_DOMAIN_TOKEN}{DEFAULT_DOMAIN_END_TOKEN}"
    )
    contrast_input_str = f"<|start_header_id|>user<|end_header_id|>\n\n{contrast_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    contrast_inputs = tokenizer(contrast_input_str, return_tensors="pt").to(device)
    
    # Get Contrast Features
    c_feats, c_weights = fm.get_k_neighbors(contrast_domain, k=3)
        
    with torch.no_grad():
        output_ids = model.generate(
            **contrast_inputs,
            domain_features=c_feats,
            domain_weights=c_weights,
            max_new_tokens=256,
            temperature=0.7,
            top_p=0.9,
            do_sample=True
        )
    resp_contrast = tokenizer.decode(output_ids[0][contrast_inputs.input_ids.shape[1]:], skip_special_tokens=True)
    print(f">> {resp_contrast}")
