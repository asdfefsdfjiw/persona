import os
import json
import torch
import torch.multiprocessing as mp
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
import re
import math
import time


MODEL_PATH = "/data/llama3-8b-instruct"
DATA_DIR = "../25domain"
OUTPUT_FILE = "user_global_preferences.jsonl"

# 10 Source Domains for Global Analysis
SOURCE_DOMAINS = [
    "Major", "Self-improvement", "Social_Media", "Family", "Forms_of_Living",
    "Technology", "Environment", "Electronics", "Religion", "Art"
]

# User Range
USER_IDS = list(range(1250)) 


TEST_MODE = True       # Set to True to run a small test batch
NUM_TEST_USERS = 4     # Number of users to process in test mode


if TEST_MODE:
    print(f"⚠️ TEST MODE ENABLED: Processing only first {NUM_TEST_USERS} users.")
    USER_IDS = USER_IDS[:NUM_TEST_USERS]

# Parameters
BATCH_SIZE = 4
MAX_INPUT_LEN = 7000  # Longer context allowance for aggregated history
MAX_NEW_TOKENS = 600

# Global Aspects
GLOBAL_ASPECTS = [
    "Global Tone Preference",
    "Cross-Domain Detail Depth",
    "General Reasoning Style",
    "Universal Interaction Pattern",
    "Evidence Requirement",
    "Exploration Willingness",
    "Core Values & Specificity"
]



def get_domain_file_path(base_dir, domain):
    path = os.path.join(base_dir, f"{domain}.jsonl")
    if os.path.exists(path): return path
    path = os.path.join(base_dir, f"{domain.replace(' ', '_')}.jsonl")
    return path if os.path.exists(path) else None

def load_and_aggregate_data(user_ids_set):
    """
    Reads data from all source domains and aggregates QA pairs by user_id.
    Returns: {user_id: "Domain: ...\nQ:...\nA:...\n..."}
    """
    print("Loading and aggregating data from 10 domains...")
    user_data_map = {uid: [] for uid in user_ids_set}
    
    for domain in tqdm(SOURCE_DOMAINS, desc="Reading Domains"):
        fpath = get_domain_file_path(DATA_DIR, domain)
        if not fpath:
            print(f"Warning: Missing file for {domain}")
            continue
            
        try:
            with open(fpath, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                        uid = obj.get('user_id')
                        if uid in user_ids_set:
                            # Extract QA pairs
                            qas = obj.get('qa', [])
                            if not qas: continue
                            
                            domain_block = f"Source Domain: {domain}\n"
                            for qa in qas:
                                q = qa.get("question", "")
                                pa = qa.get("personalized_answer", "")
                                domain_block += f"Q: {q}\nA: {pa}\n"
                            domain_block += "---\n"
                            
                            user_data_map[uid].append(domain_block)
                    except: continue
        except Exception as e:
            print(f"Error reading {domain}: {e}")

    # Join lists into single strings
    final_map = {}
    for uid, blocks in user_data_map.items():
        if blocks:
            final_map[uid] = "\n".join(blocks)
    
    return final_map

def build_global_messages(history_text):
    system_prompt = (
        "You are an expert user behavior analyst. Your task is to extract GLOBAL, DOMAIN-INDEPENDENT preferences "
        "by observing a user's interactions across multiple different domains. "
        "Focus on patterns that persist regardless of the topic."
    )
    
    user_prompt = f"""Analyze the provided Question-Answer history from 10 different domains to identify the user's stable, cross-domain preferences.

DATA (User History across domains):
{history_text[:MAX_INPUT_LEN]}

TASK:
Identify global preferences that would apply even if the user enters a completely new domain.
Focus on these aspects:
1. Global Tone Preference (e.g., Formal, witty, concise)
2. Cross-Domain Detail Depth (e.g., Always wants deep dives vs. Always wants high-level summaries)
3. General Reasoning Style (e.g., Analytical, emotional, practical)
4. Universal Interaction Pattern (e.g., Socratic, direction-instruction, chit-chat)
5. Evidence Requirement (e.g., Always asks for sources, trusts intuition)
6. Exploration Willingness (e.g., Open to new similar topics vs. Focused strictly on query)
7. Core Values & Specificity (e.g., Family-oriented, budget-conscious, efficiency-maximized)

OUTPUT FORMAT:
Return a SINGLE JSON object. keys must be exactly the 7 aspects listed above.
Example:
{{
    "Global Tone Preference": "...",
    ...
}}
Output ONLY the JSON.
"""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

def extract_json(text):
    try: return json.loads(text)
    except: pass
    try:
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match: return json.loads(match.group(0))
    except: pass
    return {"raw_output": text, "error": "JSON parsing failed"}



def worker(rank, user_data_chunk, output_queue):
    if not user_data_chunk:
        print(f"[GPU {rank}] No data assigned.")
        output_queue.put(None)
        return

    device = f"cuda:{rank}"
    print(f"[GPU {rank}] Initializing model...")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
            device_map=device
        )
        model.eval()
    except Exception as e:
        print(f"[GPU {rank}] Error loading model: {e}")
        output_queue.put(None)
        return

    print(f"[GPU {rank}] Processing {len(user_data_chunk)} users.")
    
    user_ids = list(user_data_chunk.keys())
    
    # Batch Processing
    for i in range(0, len(user_ids), BATCH_SIZE):
        batch_uids = user_ids[i : i+BATCH_SIZE]
        batch_prompts = []
        
        for uid in batch_uids:
            history = user_data_chunk[uid]
            messages = build_global_messages(history)
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            batch_prompts.append(prompt)
        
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
                    do_sample=False,
                    temperature=0.0,
                    pad_token_id=tokenizer.eos_token_id
                )
            
            gen_texts = tokenizer.batch_decode(outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            
            for uid, text in zip(batch_uids, gen_texts):
                prefs = extract_json(text)
                output_queue.put({
                    "user_id": uid,
                    "global_preferences": prefs
                })
                
        except Exception as e:
            print(f"[GPU {rank}] Batch error: {e}")
            # Ensure we don't hang the progress bar if possible, or just log
            
    print(f"[GPU {rank}] Done.")
    output_queue.put(None)



def main():
    print("=== Global Preference Generator ===")
    

    user_set = set(USER_IDS)
    user_data_map = load_and_aggregate_data(user_set)
    print(f"Aggregated data for {len(user_data_map)} users found matching ID list.")

    if not user_data_map:
        print("No data found. Exiting.")
        return

    keys = list(user_data_map.keys())
    mid = len(keys) // 2
    chunk1 = {k: user_data_map[k] for k in keys[:mid]}
    chunk2 = {k: user_data_map[k] for k in keys[mid:]}

    result_queue = mp.Queue()
    p1 = mp.Process(target=worker, args=(0, chunk1, result_queue))
    p2 = mp.Process(target=worker, args=(1, chunk2, result_queue))
    
    p1.start()
    p2.start()
    

    finished_count = 0
    total_users = len(user_data_map)
    pbar = tqdm(total=total_users, unit="user", desc="Analyzing Globals")
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        while finished_count < 2:
            try:
                item = result_queue.get(timeout=5)
                if item is None:
                    finished_count += 1
                else:
                    f.write(json.dumps(item) + "\n")
                    f.flush()
                    pbar.update(1)
            except:
                if not p1.is_alive() and not p2.is_alive() and result_queue.empty():
                    break
    
    p1.join()
    p2.join()
    pbar.close()
    print(f"\nDone. Results -> {OUTPUT_FILE}")

if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
