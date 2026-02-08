import sys
import os
import torch
import logging
import argparse
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM
import seaborn as sns

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Evaluation.config import EvalConfig
from Evaluation.utils import DataLoader, EmbeddingLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("SoftTokenViz")

def visualize_effect(checkpoint, domain="Politics", question="What do you think about tax reform?"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load Model
    logger.info("Loading Model...")
    model = AutoModelForCausalLM.from_pretrained(EvalConfig.BASE_MODEL, torch_dtype=torch.float16, device_map=device)
    tokenizer = AutoTokenizer.from_pretrained(EvalConfig.BASE_MODEL)
    
    # Prompt
    prompt = f"User: {question}\nAssistant:"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    

    with torch.no_grad():
        outputs = model(**inputs)
        logits_base = outputs.logits[0, -1, :] # Last token logits
        probs_base = torch.softmax(logits_base, dim=-1)
        
    top_k = 5
    top_probs_base, top_indices_base = torch.topk(probs_base, top_k)
    top_tokens_base = [tokenizer.decode([idx]) for idx in top_indices_base]
    

    soft_token = torch.randn(1, 1, 4096, device=device, dtype=torch.float16) 
    
    input_embeds = model.get_input_embeddings()(inputs.input_ids)
    st = soft_token.expand(input_embeds.shape[0], -1, -1)
    injected_embeds = torch.cat([st, input_embeds], dim=1)
    
    with torch.no_grad():
        outputs = model(inputs_embeds=injected_embeds)
        logits_inj = outputs.logits[0, -1, :] 
        probs_inj = torch.softmax(logits_inj, dim=-1)

    metric_probs_inj = probs_inj[top_indices_base]
    
    # Also get top injected tokens
    top_probs_inj, top_indices_inj = torch.topk(probs_inj, top_k)
    top_tokens_inj = [tokenizer.decode([idx]) for idx in top_indices_inj]

    # Visualization
    print("\n" + "="*50)
    print(f"Top-5 Token Probability Shift ({domain})")
    print("="*50)
    print(f"{'Token':<15} | {'Base Prob':<10} | {'Injected Prob':<10} | {'Change'}")
    print("-" * 55)
    for i in range(top_k):
        token = top_tokens_base[i].replace('\n', '\\n')
        p_b = top_probs_base[i].item()
        p_i = metric_probs_inj[i].item()
        print(f"{token:<15} | {p_b:.4f}     | {p_i:.4f}         | {p_i-p_b:+.4f}")
        
    # Plot
    plt.figure(figsize=(10, 6))
    x = range(top_k)
    width = 0.35
    
    plt.bar([i - width/2 for i in x], top_probs_base.cpu().numpy(), width, label='Baseline')
    plt.bar([i + width/2 for i in x], metric_probs_inj.cpu().numpy(), width, label='With Soft-token')
    
    plt.xticks(x, [t.replace('\n', '\\n') for t in top_tokens_base])
    plt.ylabel('Probability')
    plt.title(f'Probability Shift Induced by Soft-token ({domain})')
    plt.legend()
    
    path = f"results/meta_lora/effect_viz_{domain}.png"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path)
    print(f"\nPlot saved to {path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--domain", default="Politics")
    args = parser.parse_args()
    
    visualize_effect(args.checkpoint, args.domain)
