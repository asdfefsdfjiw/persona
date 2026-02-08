#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Collaborative Filtering Preference Transfer Script
Generates inferred preferences for target domains based on similar users' profiles.
Optimized for 2xV100 (SDPA, float16).
"""

import json
import os
import torch
import glob
from pathlib import Path
from typing import Dict, List, Set, Optional
from tqdm import tqdm
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
except ImportError:
    print("Error: transformers not installed.")
    exit(1)



# Define paths based on user requirements
PREF_DIR = Path("/home/wangxf/HiCUPID-main/similar_user_transfer/domain_preferences")
SIM_USER_DIR = Path("/home/wangxf/HiCUPID-main/similar_user_transfer/similar_users") 
OUTPUT_DIR = Path("/home/wangxf/HiCUPID-main/similar_user_transfer/transferred_preferences")

# Model Path
MODEL_PATH = os.environ.get("MODEL_PATH", "/data/llama3-8b-instruct")

# Task Settings
TARGET_DOMAINS = ["Technology", "Religion", "Art", "Book", "Social_Media", "Sports", "Cooking_and_Baking", "Self-improvement", "Electronics", "Forms_of_Living", "Major", "Car", "Movie", "Fashion", "Fitness", "Family", "Travel", "Environment", "Animal", "Game"]
USER_RANGE = range(0, 1250)
TOP_K_CONTEXT = 3  # Use top 5 similar users for the prompt context (even if we have more)

# Hardware Settings
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "64"))
MAX_INPUT_LEN = int(os.environ.get("MAX_INPUT_LEN", "4096"))
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "512"))


PROMPT_TEMPLATE = """The "Target User" has been identified as having very high similarity (in values and thinking styles) to the following "Neighbor Users".
We want to predict the Target User's likely preferences in the **[{domain}]** domain based on this similarity.

Below are the known preferences of the Neighbor Users in [{domain}]:

{context}

**Task**:
Synthesize a **Predicted Preference Profile** for the Target User in [{domain}].

**Reasoning Guidelines**:
1. **Consensus**: Identify dominant themes shared by multiple high-similarity neighbors.
2. **Weighting**: Give slightly more weight to neighbors with higher similarity scores.
3. **Specifics**: Infer specific concrete interests (e.g., "Values fiscal conservatism," "Prefers K-Pop," "Focuses on clean beauty ingredients") rather than vague statements.

**Output Rules**:
- Output ONLY a bulleted list of 3-5 distinct inferred preferences.
- Write directly as if describing the Target User (e.g., "• Prefers organic food...").
- Do NOT mention "Neighbor 1" or "Similarity scores" in the final output.

**Predicted Profile**:
"""



def load_similar_users(sim_dir: Path) -> Dict[int, List[dict]]:
    """
    Loads the mapping of User -> Similar Users.
    Looks for any .jsonl file in the directory (prioritizing the output from previous step).
    """
    files = list(sim_dir.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No similar user JSONL files found in {sim_dir}")
    
    # Pick the most recent file based on modification time
    target_file = sorted(files, key=os.path.getmtime)[-1]
    print(f"Loading similar users from (newest): {target_file}")
    
    sim_map = {}
    with open(target_file, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                rec = json.loads(line)
                uid = rec.get("user_id")
                # Structure: {"user_id": 1, "similar_users": [{"id": 2, "score": 0.9}, ...]}
                sims = rec.get("similar_users", [])
                if uid is not None:
                    sim_map[int(uid)] = sims
            except json.JSONDecodeError:
                continue
    return sim_map

def load_domain_preferences(domain: str) -> Dict[int, str]:
    """Loads all user preferences for a specific domain into memory."""
    # File pattern: {domain}_preferences.jsonl
    # Note: Dealing with potential file naming variations
    file_path = PREF_DIR / f"{domain}_preferences.jsonl"
    
    # Fallback search if exact name doesn't exist
    if not file_path.exists():
        candidates = list(PREF_DIR.glob(f"*{domain}*.jsonl"))
        if candidates:
            file_path = candidates[0]
        else:
            print(f" Preference file for domain '{domain}' not found in {PREF_DIR}.")
            return {}

    print(f"   Reading prefs: {file_path.name}")
    prefs = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                rec = json.loads(line)
                uid = rec.get("user_id")
                text = rec.get("preferences", "")
                if uid is not None and text:
                    prefs[int(uid)] = text
            except Exception:
                continue
    return prefs

def build_prompt_context(neighbors: List[dict], neighbor_prefs_map: Dict[int, str]) -> str:
    """Builds the context string from neighbor preferences."""
    # neighbors list: [{"id": 123, "score": 0.95}, ...]
    
    buffer = []
    valid_count = 0
    
    # Sort neighbors by score descending just in case
    sorted_neighbors = sorted(neighbors, key=lambda x: x.get("score", 0), reverse=True)
    
    for i, neighbor in enumerate(sorted_neighbors[:TOP_K_CONTEXT]):
        nid = neighbor.get("id")
        score = neighbor.get("score", 0)
        
        pref_text = neighbor_prefs_map.get(nid)
        
        # Cleanup preference text (remove "No data", empty lines)
        if not pref_text or "No data available" in pref_text:
            continue
            
        # Clean bullets for prompt compactness
        clean_lines = [line.strip() for line in pref_text.split('\n') if line.strip() and line.strip() != "•"]
        clean_text = "\n".join(clean_lines)
        
        if clean_text:
            buffer.append(f"--- [Neighbor {i+1}] (Similarity: {score:.2f}) ---")
            buffer.append(clean_text)
            buffer.append("") # spacer
            valid_count += 1
            
    if valid_count == 0:
        return ""
        
    return "\n".join(buffer)

def clean_output(text: str) -> str:
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    bullets = [line for line in lines if line.startswith("•") or line.startswith("-")]
    if not bullets:
        # If model didn't bullet, take first few sentences?
        # Or usually it obeys. Let's return raw if no bullets found, or just empty if garbage.
        return text if len(text) < 500 else text[:500] + "..."
    return "\n".join(bullets[:5])


def load_model():
    print("🚀 Initializing Model on GPU (Dual V100 Configuration)...")
    print(f"   Model: {MODEL_PATH}")
    
    if not torch.cuda.is_available():
        print("CUDA not available!")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    
    # V100 Optimization:
    # - Use float16 (V100 tensor cores are optimized for fp16)
    # - Use SDPA (PyTorch 2.0+ scaled dot product attention)
    model_kwargs = {
        "device_map": "auto",
        "trust_remote_code": True,
        "torch_dtype": torch.float16, 
        "attn_implementation": "sdpa"
    }
    
    print(" Using SDPA (Scaled Dot Product Attention).")
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, **model_kwargs)
    model.eval()
    return model, tokenizer

def generate_batch(model, tokenizer, prompts: List[str], desc: str):
    results = []
    batch_size = BATCH_SIZE
    total = len(prompts)
    
    pbar = tqdm(total=total, desc=desc, ncols=100)
    i = 0
    
    while i < total:
        batch_prompts = prompts[i : i+batch_size]
        try:
            inputs = tokenizer(
                batch_prompts, 
                return_tensors="pt", 
                padding=True, 
                truncation=True, 
                max_length=MAX_INPUT_LEN
            ).to(model.device)
            
            with torch.inference_mode():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    do_sample=True,
                    temperature=0.6, # Slightly lower temp for more consistent inference
                    top_p=0.9
                )
            
            input_len = inputs.input_ids.shape[1]
            decoded = tokenizer.batch_decode(outputs[:, input_len:], skip_special_tokens=True)
            results.extend(decoded)
            
            i += len(batch_prompts)
            pbar.update(len(batch_prompts))
            
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                results.append("Error: OOM")
                i += 1
                pbar.update(1)
                torch.cuda.empty_cache()
                continue
            batch_size = max(1, batch_size // 2)
            print(f"\nOOM. Reducing batch size to {batch_size}...")
            torch.cuda.empty_cache()
            
    pbar.close()
    return results


def main():
    print("=== Collaborative Preference Transfer (CF-LLM) ===")

    if not PREF_DIR.exists():
        print(f" Error: Preference directory not found: {PREF_DIR}")
        return
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_model()
    try:
        sim_user_map = load_similar_users(SIM_USER_DIR)
    except FileNotFoundError as e:
        print(f" {e}")
        return

    target_users_list = list(USER_RANGE)
    
    for domain in TARGET_DOMAINS:
        print(f"\n──────────────────────────────────────────")
        print(f"Processing Target Domain: {domain}")
        print(f"──────────────────────────────────────────")
        
        output_file = OUTPUT_DIR / f"{domain}_transferred_preferences.jsonl"
        if output_file.exists():
            print(f"output exists: {output_file.name}. Skipping.")
            continue
            
        print(f"   Loading '{domain}' data for lookup...")
        domain_prefs = load_domain_preferences(domain)
        if not domain_prefs:
            print(" No preference data found. Skipping domain.")
            continue
            

        prompts = []
        valid_uids = [] # Users who actually have enough neighbor info to generate
        
        print("   Construction prompts...")
        for uid in target_users_list:
            # Get neighbors for this user
            neighbors = sim_user_map.get(uid, [])
            if not neighbors:
                # Need to handle cold start? Or just output empty?
                # For now let's just skip generation for isolated users
                continue
                
            # Build context from neighbors' domain_prefs
            context = build_prompt_context(neighbors, domain_prefs)
            if not context:
                # Neighbors exist but have no data in this domain
                continue
                
            prompt_content = PROMPT_TEMPLATE.format(domain=domain, context=context)
            formatted_prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt_content}],
                tokenize=False,
                add_generation_prompt=True
            )
            prompts.append(formatted_prompt)
            valid_uids.append(uid)

        print(f"   Generating predictions for {len(valid_uids)} users...")
        if not prompts:
            print("   No valid prompts created.")
            continue
            
        raw_outputs = generate_batch(model, tokenizer, prompts, desc=f"Transfer: {domain}")

        print(f"   Result saving to {output_file.name}...")
        with open(output_file, 'w', encoding='utf-8') as f:
            for uid, raw_text in zip(valid_uids, raw_outputs):
                clean_pref = clean_output(raw_text)
                out_obj = {
                    "user_id": uid,
                    "target_domain": domain,
                    "inferred_preferences": clean_pref,
                    "source_method": "collaborative_transfer",
                    # "raw": raw_text # Uncomment for debug
                }
                f.write(json.dumps(out_obj, ensure_ascii=False) + "\n")
                
    print("\n All transfer tasks completed.")
    print(f"Results in: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
