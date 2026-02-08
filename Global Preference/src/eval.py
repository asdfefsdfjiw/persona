import torch
try:
    import torch_npu
    from torch_npu.contrib import transfer_to_npu
except ImportError:
    pass
from torch.utils.data import DataLoader
import argparse
from tqdm import tqdm
import json
import numpy as np
import os
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from models import GlobalPreferenceExtractor, DownstreamLLM, DomainClassifier
from data import MultiDomainUserDataset, collate_fn

def get_device():
    if hasattr(torch, 'npu') and torch.npu.is_available():
        return torch.device("npu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def evaluate(args):
    device = get_device()
    print(f"Using device: {device}")
    
    print("Loading Base Model...")
    # Load Base Model in FP32
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model, 
        torch_dtype=torch.float32
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        base_model.config.pad_token_id = base_model.config.eos_token_id

    print(f"Loading LoRA weights from {args.checkpoint_path}...")
    # Load LoRA Adapter
    model = PeftModel.from_pretrained(base_model, args.checkpoint_path)
    model.eval()
    
    # Wrap in GlobalPreferenceExtractor interface for easy generation
    # We reconstruct the class manually or modify the class to accept existing model
    # Simpler: Use the class but inject the model
    policy_model = GlobalPreferenceExtractor(args.base_model, device=device, use_lora=False)
    policy_model.model = model # Swap base with PeftModel
    policy_model.tokenizer = tokenizer
    
    # Downstream LLM (Reference/QA Model) uses the same base model (frozen, no adapter context)
    downstream_llm = DownstreamLLM(base_model, tokenizer, device=device)
    
    if args.domain_clf_path:
        domain_classifier = DomainClassifier(num_domains=args.num_domains, device=device, load_path=args.domain_clf_path)
        domain_classifier.eval()
    else:
        domain_classifier = None
    
    # Load Evaluation Data
    print(f"Loading Eval Dataset from {args.data_path} (Target: {args.target_domain})...")
    dataset = MultiDomainUserDataset(args.data_path, mode='eval', target_domain=args.target_domain)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    
    results = []
    total_utility = 0
    total_domain_entropy = 0
    count = 0
    
    print("Starting Evaluation...")
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader)):
            history_a_list = batch['history_a']
            queries = batch['query']
            y_pos_list = batch['y_pos']
            y_neg_list = batch['y_neg']
            domains = batch['domain']
            
            # Generate Summary (z) using Policy Model (LoRA Active)
            summaries, _ = policy_model.generate_summary(history_a_list, max_new_tokens=300)
            
            for i in range(len(summaries)):
                z = summaries[i]
                q = queries[i]
                y_pos = y_pos_list[i]
                y_neg = y_neg_list[i]
                dom = domains[i]
                
                # Metric 1: Utility (Impact on Downstream Task)
                # Ensure Adapter is DISABLED for Downstream LLM eval if we want "standard" Llama behavior
                # But 'base_model' object is wrapped in 'PeftModel'.
                # We need context manager: model.disable_adapter()
                with model.disable_adapter():
                    log_p_pos_z = downstream_llm.get_log_prob(q, z, y_pos)
                    log_p_neg_z = downstream_llm.get_log_prob(q, z, y_neg)
                    
                    # Baseline (Empty summary)
                    log_p_pos_base = downstream_llm.get_log_prob(q, "", y_pos)
                    log_p_neg_base = downstream_llm.get_log_prob(q, "", y_neg)
                
                margin_z = log_p_pos_z - log_p_neg_z
                margin_base = log_p_pos_base - log_p_neg_base
                utility_gain = margin_z - margin_base
                
                # Metric 2: Domain Agnosticism (Entropy)
                if domain_classifier:
                    entropy = domain_classifier.get_entropy([z]).item()
                else:
                    entropy = 0.0
                
                results.append({
                    "domain": dom,
                    "query": q,
                    "summary_z": z,
                    "utility_gain": utility_gain,
                    "domain_entropy": entropy
                })
                
                total_utility += utility_gain
                total_domain_entropy += entropy
                count += 1
                
    avg_utility = total_utility / count if count > 0 else 0
    avg_entropy = total_domain_entropy / count if count > 0 else 0
    
    print(f"Evaluation Complete | Samples: {count}")
    print(f"Avg Utility Gain: {avg_utility:.4f}")
    print(f"Avg Domain Entropy: {avg_entropy:.4f}")
    
    output_file = os.path.join(args.output_dir, f"eval_results_{args.target_domain}.json")
    with open(output_file, 'w') as f:
        json.dump({
            "metrics": {"utility": avg_utility, "entropy": avg_entropy},
            "details": results
        }, f, indent=4)
    print(f"Results saved to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct")
    # downstream_model is implicitly the base model
    parser.add_argument("--checkpoint_path", type=str, required=True, help="Path to LoRA checkpoint folder")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--target_domain", type=str, default="Politics")
    parser.add_argument("--domain_clf_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="./eval_output")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_domains", type=int, default=5)
    
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    evaluate(args)
