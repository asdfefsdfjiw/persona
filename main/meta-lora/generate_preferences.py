import os
import json
import torch
import torch.multiprocessing as mp
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
import re
import time
import math


# Model and Data Paths
MODEL_PATH = "/data/llama3-8b-instruct"
DATA_DIR = "../25domain"  # Relative to this script
OUTPUT_FILE = "user_domain_preferences.jsonl"

# Domains to analyze
DOMAINS = [
    "Major", "Self-improvement", "Social_Media", "Family", "Forms_of_Living",
    "Technology", "Environment", "Electronics", "Religion", "Art",
    "Politics", "Music", "Finance", "Beauty", "Food"
]

# User Range
USER_IDS = list(range(1250)) # 0 to 1249


TEST_MODE = True        # Set to True to run a small test batch
NUM_TEST_USERS = 4      # Number of users to process in test mode


if TEST_MODE:
    print(f"⚠️ TEST MODE ENABLED: Processing only first {NUM_TEST_USERS} users.")
    USER_IDS = USER_IDS[:NUM_TEST_USERS]

# Processing Parameters
BATCH_SIZE = 4      # Adjusted for V100 32GB (Safely fits 8B model with long context)
MAX_INPUT_LEN = 6000 # Truncate input to leave room generation (Llama 3 8k context)
MAX_NEW_TOKENS = 512

# Analysis Aspects
ASPECTS = [
    "Tone & Politeness",
    "Detail Depth", 
    "Reasoning Style",
    "Interaction Pattern",
    "Evidence & Citation Preference",
    "Exploration vs Directness",
    "detail_and_specificity"
]



def get_domain_file_path(base_dir, domain):
    """Find the correct file path handling potential naming differences (spaces vs underscores)."""
    # Check exact match
    path = os.path.join(base_dir, f"{domain}.jsonl")
    if os.path.exists(path):
        return path
    # Check underscore replacement
    path = os.path.join(base_dir, f"{domain.replace(' ', '_')}.jsonl")
    if os.path.exists(path):
        return path
    return None

def build_messages(user_data, domain):
    """Construct the prompt for Llama 3."""
    
    # 1. Format Dialogues
    dialogues_text = ""
    dialogues = user_data.get("dialogues", [])
    # Limit to last 5 dialogues to fit context if many exists, or all if short
    for d in dialogues[-5:]: 
        for turn in d.get("conversation", []):
            role = turn.get('speaker', 'unknown')
            text = turn.get('text', '')
            dialogues_text += f"{role}: {text}\n"
        dialogues_text += "---\n"
    
    # 2. Format QA
    qa_text = ""
    qas = user_data.get("qa", [])
    for qa in qas:
        q = qa.get("question", "")
        pa = qa.get("personalized_answer", "")
        qa_text += f"Q: {q}\nA: {pa}\n"
            
    # 3. Format Metadata
    meta_text = ""
    metas = user_data.get("metadata", [])
    for m in metas:
        meta_text += f"- {json.dumps(m)}\n"

    system_prompt = (
        "You are an expert user behavior analyst designed to extract personalized preferences from interaction history. "
        "Output ONLY valid JSON."
    )
    
    user_prompt = f"""Analyze the user's preferences in the domain '{domain}' based on the provided data.

DATA:
[Dialogues]
{dialogues_text[:3000]} 

[Q&A]
{qa_text[:1500]}

[Metadata]
{meta_text[:1000]}

TASK:
Analyze the user's preferences focusing on these specific aspects:
1. Tone & Politeness
2. Detail Depth
3. Reasoning Style
4. Interaction Pattern
5. Evidence & Citation Preference
6. Exploration vs Directness
7. detail_and_specificity

OUTPUT FORMAT:
Return a SINGLE JSON object. Keys must be exactly the 7 aspects listed above. Values should be concise, insightful descriptions.
Example:
{{
    "Tone & Politeness": "...",
    "Detail Depth": "...",
    ...
}}
Do not write any introductory or concluding text. Only the JSON object.
"""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

def extract_json(text):
    """Robustly extract JSON object from text."""
    try:
        # Try full parse first
        return json.loads(text)
    except:
        pass
    
    # Try regex finding first { and last }
    try:
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            json_str = match.group(0)
            return json.loads(json_str)
    except:
        pass
    
    # Fallback: return raw text if parsing fails
    return {"raw_output": text, "error": "JSON parsing failed"}


def worker(rank, user_ids_chunk, output_queue):
    device = f"cuda:{rank}"
    print(f"[GPU {rank}] Initializing model on {device}...")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left" # Important for batched generation
        
        # Load Model with SDPA acceleration and FP16
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
            device_map=device
        )
        model.eval()
    except Exception as e:
        print(f"[GPU {rank}] CRITICAL ERROR loading model: {e}")
        output_queue.put(None)
        return

    print(f"[GPU {rank}] Model loaded. Scheduled to process {len(user_ids_chunk)} users.")

    # Iterate over domains
    for domain in DOMAINS:
        fpath = get_domain_file_path(DATA_DIR, domain)
        if not fpath:
            print(f"[GPU {rank}] Skipping {domain}: File not found.")
            continue
        
        # Load Data for this domain
        # Filter for assigned users in memory (dataset size assumed manageable for 32GB RAM)
        domain_user_data = []
        try:
            with open(fpath, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                        if obj.get('user_id') in user_ids_chunk:
                            domain_user_data.append(obj)
                    except: continue
        except Exception as e:
            print(f"Error reading {fpath}: {e}")
            continue

        if not domain_user_data:
            continue
            
        # Process in Batches
        num_batches = math.ceil(len(domain_user_data) / BATCH_SIZE)
        
        for i in range(0, len(domain_user_data), BATCH_SIZE):
            batch = domain_user_data[i : i+BATCH_SIZE]
            
            # Prepare Prompts
            batch_prompts = []
            for item in batch:
                messages = build_messages(item, domain)
                full_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                batch_prompts.append(full_prompt)
            
            # Tokenize & Generate
            try:
                inputs = tokenizer(
                    batch_prompts, 
                    return_tensors="pt", 
                    padding=True, 
                    truncation=True, 
                    max_length=MAX_INPUT_LEN
                ).to(device)
                
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=MAX_NEW_TOKENS,
                        do_sample=False,    # Greedy decoding for consistency and speed
                        temperature=0.0,
                        pad_token_id=tokenizer.eos_token_id
                    )
                
                # Decode
                generated_texts = tokenizer.batch_decode(outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
                
                # Package Results
                for item, gen_text in zip(batch, generated_texts):
                    preferences = extract_json(gen_text)
                    result = {
                        "user_id": item['user_id'],
                        "domain": domain,
                        "preferences": preferences
                    }
                    output_queue.put(result)
                    
            except Exception as e:
                print(f"[GPU {rank}] Error in batch generation: {e}")
                # Try to salvage partial results or skip
        
        # Explicit garbage collection helps?
        del domain_user_data
        
    print(f"[GPU {rank}] Finished all domains.")
    output_queue.put(None)



def main():
    print("Starting Preference Generation...")
    print(f"Domains: {DOMAINS}")
    print(f"Users: {len(USER_IDS)} (split across 2 GPUs)")
    
    # Split users
    mid_point = len(USER_IDS) // 2
    chunk1 = set(USER_IDS[:mid_point])
    chunk2 = set(USER_IDS[mid_point:])
    
    # Queue for collecting results
    result_queue = mp.Queue()
    
    # Processes
    p1 = mp.Process(target=worker, args=(0, chunk1, result_queue))
    p2 = mp.Process(target=worker, args=(1, chunk2, result_queue))
    
    p1.start()
    p2.start()
    
    # Monitor and Write
    total_estimated = len(USER_IDS) * len(DOMAINS)
    pbar = tqdm(total=total_estimated, unit="profile", desc="Generating")
    
    finished_workers = 0
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f_out:
        while finished_workers < 2:
            try:
                # Wait for result with timeout
                item = result_queue.get(timeout=10)
                if item is None:
                    finished_workers += 1
                else:
                    # Write immediately to file
                    f_out.write(json.dumps(item) + "\n")
                    f_out.flush()
                    pbar.update(1)
            except:
                # Timeout, check if processes are alive
                if not p1.is_alive() and not p2.is_alive() and result_queue.empty():
                    break
                    
    p1.join()
    p2.join()
    pbar.close()
    print(f"\nDone! Results saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    # Ensure spawn method for CUDA multiprocessing
    mp.set_start_method('spawn', force=True)
    main()
