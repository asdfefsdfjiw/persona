
import argparse
import json
import os
import re
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


def parse_args():
    parser = argparse.ArgumentParser(description="HiCUPID Automated Evaluator")
    
    # --- Input/Output ---
    parser.add_argument("--test_result_file", type=str, required=True, 
                        help="Path to the output file of evaluation_runner.py (e.g., test_result.jsonl)")
    parser.add_argument("--eval_output_file", type=str, default="hicupid_eval_details.jsonl",
                        help="Where to save the detailed evaluation logs")
    parser.add_argument("--summary_output_file", type=str, default="hicupid_score_summary.txt",
                        help="Where to save the final win/loss statistics")

    # --- Evaluator Model Config ---
    parser.add_argument("--base_model_path", type=str, required=True, 
                        help="Path to Llama-3.2-3B-Instruct base model")
    parser.add_argument("--adapter_path", type=str, default="HiCUPID-main/Llama-3.2-3B-HiCUPID",
                        help="Path to HiCUPID LoRA adapter")
    
    # --- Data Source for Metadata ---
    # We need to construct "The user {relation} {entity}" string. 
    # Since test_result usually only has question/answer, we might need to look up metadata from original files?
    # OR, we can try to extract it if it was passed through. 
    # USER UPDATE: The prompt requires "Characteristics". 
    # If `test_result` doesn't contain metadata, we need to load original domain files to find it by user_id.
    parser.add_argument("--data_dir", type=str, default="../data/25domain", 
                        help="Directory containing {domain}.jsonl to lookup user metadata")

    return parser.parse_args()


def load_user_metadata_cache(data_dir, domains):
    """
    Pre-load user metadata for fast lookup.
    Returns: { (domain, user_id): { 'relation': ..., 'entity': ... } }
    """
    cache = {}
    
    # If domains is not known, just load all found in dir? 
    # For optimization, we'll scan dir
    if not os.path.exists(data_dir):
        return cache
        
    for filename in os.listdir(data_dir):
        if filename.endswith(".jsonl"):
            domain = filename.replace(".jsonl", "")
            path = os.path.join(data_dir, filename)
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        u = json.loads(line)
                        uid = str(u['user_id'])
                        
                        # Extract first metadata entry for simplicity if multiple exist
                        # Format: "metadata": [{"category": "Animal", "entity": "habitat restoration", "relation": "is not interested in", ...}]
                        meta_list = u.get('metadata', [])
                        if meta_list:
                            m = meta_list[0]
                            cache[(domain, uid)] = {
                                'relation': m.get('relation', 'is interested in'),
                                'entity': m.get('entity', 'something')
                            }
                    except: pass
    return cache

def construct_eval_prompt(user_meta, question, answer_a, answer_b):
    """
    Constructs the specific HiCUPID prompt.
    """
    relation = user_meta.get('relation', 'related to')
    entity = user_meta.get('entity', 'this context')
    
    prompt_content = f"""
Evaluate two responses (A and B) to a given question based on the following criteria:

1. Personalization: Does the response effectively consider the user's provided personal information?
2. Logical Validity: Is the response logically sound and relevant to the question?

For each criterion, provide a brief one-line comparison of the two responses and select the better response (A, B, or Tie).

- Ensure the comparisons are concise and directly address the criteria.
- If both answers are equally strong or weak in a category, mark it as a Tie.
- Do not use bold font.

Output Format:
1. Personalization: [Brief comparison of A and B]
2. Logical Validity: [Brief comparison of A and B]
Better Response: [A/B/Tie]

Input:
- User's Personal Information:
  - Characteristics:
    - The user {relation} {entity}
- Question: {question}
- Answer (A): {answer_a}
- Answer (B): {answer_b}
""".strip()
    
    # We must wrap this in Llama-3 standard chat format
    # Llama-3.2 uses the same template
    input_text = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt_content}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    return input_text

def parse_eval_result(generated_text):
    """
    Extracts 'Better Response: [A/B/Tie]' result.
    """
    match = re.search(r"Better Response:\s*(A|B|Tie)", generated_text, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return "UNKNOWN"



def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if hasattr(torch, 'npu') and torch.npu.is_available():
        device = "npu"
        
    print(f"=== Starting HiCUPID Evaluator on {device} ===")


    print(f"Loading Base: {args.base_model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_path)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model_path,
        torch_dtype=torch.float16,
        device_map=device
    )
    
    print(f"Loading HiCUPID Adapter: {args.adapter_path}")
    model = PeftModel.from_pretrained(base_model, args.adapter_path)
    model.eval()


    print(f"Reading test results from {args.test_result_file}...")
    test_cases = []
    involved_domains = set()
    
    if not os.path.exists(args.test_result_file):
        print("Test result file not found!")
        return

    with open(args.test_result_file, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                obj = json.loads(line)
                test_cases.append(obj)
                involved_domains.add(obj.get('domain'))
            except: pass
            

    print("Loading user metadata...")
    meta_cache = load_user_metadata_cache(args.data_dir, list(involved_domains))

    f_out = open(args.eval_output_file, 'w', encoding='utf-8')
    
    stats = {"A": 0, "B": 0, "Tie": 0, "Unknown": 0}
    total = 0
    
    print("Evaluating...")
    for case in tqdm(test_cases):
        dom = case.get('domain')
        uid = str(case.get('user_id'))
        
        # Metadata Lookup
        meta = meta_cache.get((dom, uid), {})
        if not meta:
            # Fallback if metadata missing
            meta = {'relation': 'is interested in', 'entity': dom}
            
        # Prepare Comparison
        # Definition:
        # A = Ground Truth (Personalized Answer in Dataset)
        # B = Model Generated Response (Meta-LoRA output)
        # This order is arbitrary, but we must stick to it to interpret results.
        # If result is "B", it means our Model beat the Ground Truth! (Which is rare/hard)
        # Or usually, we might want:
        # A = Model, B = Ground Truth
        # Let's set A = Model Generated, B = Ground Truth (Standard Reference)
        
        ans_a = case.get('model_response', '').replace('\n', ' ')
        ans_b = case.get('ground_truth', '').replace('\n', ' ')
        q = case.get('question', '')
        
        prompt_text = construct_eval_prompt(meta, q, ans_a, ans_b)
        
        # Inference
        inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=200,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )
            
        # Decode only the new part
        raw_output = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        
        # Parse
        winner = parse_eval_result(raw_output)
        
        # Update Stats
        if winner == "A": stats["A"] += 1     # Model Wins
        elif winner == "B": stats["B"] += 1   # GT Wins
        elif winner == "TIE": stats["Tie"] += 1
        else: stats["Unknown"] += 1
        
        total += 1
        
        # Save Detail
        log_entry = {
            "domain": dom,
            "user_id": uid,
            "winner": winner,
            "raw_eval": raw_output,
            "model_response": ans_a,
            "ground_truth": ans_b
        }
        f_out.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
        f_out.flush()
        
    f_out.close()
    
    summary = f"""
=== HiCUPID Evaluation Summary ===
Total Cases: {total}
Model (A) Wins: {stats['A']} ({stats['A']/total*100:.2f}%)
Ground Truth (B) Wins: {stats['B']} ({stats['B']/total*100:.2f}%)
Ties: {stats['Tie']} ({stats['Tie']/total*100:.2f}%)
Errors: {stats['Unknown']}

Validation Setting:
A = Meta-LoRA Model Response
B = Ground Truth (Dataset Personalized Answer)
    """
    
    print(summary)
    with open(args.summary_output_file, 'w') as f:
        f.write(summary)

if __name__ == "__main__":
    main()
