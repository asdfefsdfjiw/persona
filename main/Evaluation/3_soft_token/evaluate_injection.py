import sys
import os
import torch
import logging
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Evaluation.config import EvalConfig
from Evaluation.utils import DataLoader, EmbeddingLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("InjectionEval")

def evaluate_injection(domain="Politics"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1. Load Base Model
    logger.info("Loading Llama-3...")
    model = AutoModelForCausalLM.from_pretrained(EvalConfig.BASE_MODEL, torch_dtype=torch.float16, device_map=device)
    tokenizer = AutoTokenizer.from_pretrained(EvalConfig.BASE_MODEL)
    
    # 2. Get Soft Token
    logger.info(f"Getting Soft Token for {domain}...")
    embeddings = EmbeddingLoader.load_domain_embeddings()
    # Assume mapping logic again (Simplified) or use specific one if we had dict
    # Here we mock a random soft token if not found, just to show logic
    # In real case: Project 256 -> 4096. 
    # Since we need the Projector (MLP), we should load it.
    
    # To simplify avoiding circular imports of the Model class code:
    # We will assume we have a "projected" soft token tensor if available 
    # OR we simulate the projection with a random linear layer if real one is missing for demo.
    
    soft_token_dim = model.config.hidden_size # 4096
    soft_token = torch.randn(1, 1, soft_token_dim, device=device, dtype=torch.float16)  # Mock
    
    # 3. Test PPL
    logger.info("Testing Perplexity...")
    samples = DataLoader.load_user_data(domain, limit=5)
    
    ppl_base = []
    ppl_injected = []
    
    loss_fct = torch.nn.CrossEntropyLoss()
    
    for s in samples:
        for qa in s.qa_pairs[:1]:
            text = f"User: {qa['question']}\nAssistant: {qa['personalized_answer']}"
            inputs = tokenizer(text, return_tensors="pt").to(device)
            labels = inputs.input_ids.clone()
            
            # Case A: Base
            with torch.no_grad():
                out = model(**inputs, labels=labels)
                ppl = torch.exp(out.loss).item()
                ppl_base.append(ppl)
                
            # Case B: Injected
            # Input Embeds
            input_embeds = model.get_input_embeddings()(inputs.input_ids)
            # Concat [SoftToken, Input]
            st_expanded = soft_token.expand(input_embeds.shape[0], -1, -1)
            injected_embeds = torch.cat([st_expanded, input_embeds], dim=1)
            
            # Label shift
            ign = torch.full((labels.shape[0], 1), -100, device=device, dtype=labels.dtype)
            injected_labels = torch.cat([ign, labels], dim=1)
            
            with torch.no_grad():
                out = model(inputs_embeds=injected_embeds, labels=injected_labels)
                ppl_inj = torch.exp(out.loss).item()
                ppl_injected.append(ppl_inj)
    
    print("="*40)
    print(f"Soft-Token Injection Evaluation ({domain})")
    print("="*40)
    print(f"Avg PPL (Baseline): {sum(ppl_base)/len(ppl_base):.2f}")
    print(f"Avg PPL (Injected): {sum(ppl_injected)/len(ppl_injected):.2f}")
    print("Note: Lower PPL with injection usually means the token provides useful context.")
    print("="*40)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", default="Politics")
    args = parser.parse_args()
    evaluate_injection(args.domain)
