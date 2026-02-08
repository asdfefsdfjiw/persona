

import sys
import os
import torch
import json
import logging
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Evaluation.config import EvalConfig
from Evaluation.utils import DataLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("UtilityEval")

def calculate_ppl(model, tokenizer, text, device):
    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids.to(device)
    target_ids = input_ids.clone()
    
    with torch.no_grad():
        outputs = model(input_ids, labels=target_ids)
        if torch.isnan(outputs.loss):
            return float("inf")
        loss = outputs.loss
        
    return torch.exp(loss).item()

def evaluate_utility(checkpoint=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    logger.info(f"Loading base model: {EvalConfig.BASE_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(EvalConfig.BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(EvalConfig.BASE_MODEL, torch_dtype=torch.float16, device_map=device)
    model.eval()
    
    # Load Global Prefs
    prefs_path = EvalConfig.GLOBAL_PREF_PATH
    user_prefs = {}
    try:
        with open(prefs_path, 'r') as f:
            for line in f:
                d = json.loads(line)
                user_prefs[d['user_id']] = d.get('summary') or d.get('preference')
    except:
        logger.error("Could not load preferences")
        return

    # Load Test Data (Target Domains)
    domains = EvalConfig.TARGET_DOMAINS[:2] # Test on first 2 target domains
    
    ppl_with_summ = []
    ppl_without_summ = []
    
    logger.info("Calculating Perplexity...")
    for domain in domains:
        try:
            samples = DataLoader.load_user_data(domain, limit=20)
            for s in tqdm(samples, desc=f"Eval {domain}"):
                pref = user_prefs.get(s.user_id)
                if not pref: continue
                
                # Test on QA pairs
                for qa in s.qa_pairs:
                    q = qa['question']
                    a = qa['personalized_answer']
                    
                    # Prompt without summary
                    text_no = f"User: {q}\nAssistant: {a}"
                    ppl_no = calculate_ppl(model, tokenizer, text_no, device)
                    ppl_without_summ.append(ppl_no)
                    
                    # Prompt with summary
                    text_with = f"User Profile: {pref}\nUser: {q}\nAssistant: {a}"
                    ppl_with = calculate_ppl(model, tokenizer, text_with, device)
                    ppl_with_summ.append(ppl_with)
                    
        except Exception as e:
            logger.error(f"Error evaluating domain {domain}: {e}")
            
    avg_ppl_no = sum(ppl_without_summ)/len(ppl_without_summ) if ppl_without_summ else 0
    avg_ppl_with = sum(ppl_with_summ)/len(ppl_with_summ) if ppl_with_summ else 0
    
    print("="*40)
    print("Utility Evaluation (Perplexity)")
    print("="*40)
    print(f"PPL without Summary: {avg_ppl_no:.2f}")
    print(f"PPL with Summary:    {avg_ppl_with:.2f}")
    print(f"Improvement:         {avg_ppl_no - avg_ppl_with:.2f}")
    print("="*40)

if __name__ == "__main__":
    evaluate_utility()
