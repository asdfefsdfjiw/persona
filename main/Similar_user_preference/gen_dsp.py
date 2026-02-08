#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Improved User Domain Preference Extraction Script
Optimized for A100 (Flash Attention 2, bfloat16)
"""

import os
import json
import torch
from pathlib import Path
from typing import Dict, List, Set, Optional
from tqdm import tqdm
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
except ImportError:
    print("Error: transformers not installed. Please install it.")
    exit(1)


# Define base paths - Automatically finds workspace root relative to this script
# Script location: Similar_user_preference/gen_dsp.py
# Root location: ../
BASE_PATH = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_PATH / "data" / "25domain"
OUTPUT_DIR = BASE_PATH / "data" / "domain_preferences"

# Model Path (Warning: Ensure this matches your A100 server path)
MODEL_PATH = os.environ.get("MODEL_PATH", "/data/llama3-8b-instruct")

# Task Settings
DOMAINS_TO_PROCESS = [
    "Book", "Social_Media", "Sports", "Cooking_and_Baking", "Self-improvement",
    "Electronics", "Forms_of_Living", "Car", "Movie", "Fashion",
    "Fitness", "Family", "Travel", "Animal", "Game"
]
USER_RANGE = range(0, 1250)

# Hardware / Acceleration Settings
# Optimized defaults for 2xV100
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "64")) 
MAX_INPUT_LEN = int(os.environ.get("MAX_INPUT_LEN", "4096"))
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "512"))


PROMPT_TEMPLATE = """Analyze the following user interaction data from the [{domain}] domain to build a specialized "User Persona Profile".

[Data Source]:
{context}

[Objective]:
Identify key preferences, core beliefs, and communication styles. This profile will be used to instruct an AI assistant to generate responses that are:
1. Logically consistent with the user's established views and facts (Logical Consistency).
2. Highly personalized to the user's specific interests and tone (personalization).

[Analysis Requirements]:
- Extract 3 to 6 distinct insights.
- Look for:
  * explicit likes/dislikes (e.g., "Prefers Sci-Fi over Romance").
  * underlying values (e.g., "Values environmental sustainability").
  * stylistic traits (e.g., "Uses short sentences", "Asks technical questions").
- Do not summarize the conversation; extract the *user traits* implied by it.

[Output Format]:
- Provide ONLY a bulleted list.
- Start each bullet with "• ".
- Be concise.

[Output]:
"""


def load_user_data(domain: str, user_ids: Set[int]) -> Dict[int, dict]:
    """Loads data for specific users from the domain jsonl file."""
    # Handle occasional file naming differences if any, though standard is {domain}.jsonl
    file_path = DATA_DIR / f"{domain}.jsonl"
    if not file_path.exists():
        print(f"File not found: {file_path}")
        return {}
    
    records = {}
    print(f" Reading {file_path.name}...")
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                item = json.loads(line)
                uid = item.get("user_id")
                if uid is not None and int(uid) in user_ids:
                    records[int(uid)] = item
            except json.JSONDecodeError:
                continue
    return records

def build_context_string(record: dict) -> str:

    buffer = []
    

    dialogues = record.get("dialogues", [])
    for idx, d in enumerate(dialogues):
        conv = d.get("conversation", [])
        if not conv:
            continue
        
        # Get last 3 turns
        # slice -3: gives the last 3 elements
        last_turns = conv[-3:] if len(conv) > 3 else conv
        
        if last_turns:
            buffer.append(f"--- Dialogue {idx+1} (Excerpt) ---")
            for turn in last_turns:
                speaker = turn.get("speaker", "unknown")
                text = turn.get("text", "")
                buffer.append(f"{speaker}: {text}")

    qas = record.get("qa", [])
    if qas:
        buffer.append("\n--- Self-Reflection Q&A ---")
        for qa in qas:
            q = qa.get("question", "")
            pa = qa.get("personalized_answer", "")
            # general_answer is ignored as personalized_answer contains the user-specific info
            if q or pa:
                buffer.append(f"Q: {q}")
                buffer.append(f"A: {pa}")
                
    return "\n".join(buffer)

def clean_model_output(text: str) -> str:
    """Cleans the raw generation to extracting just bullet points."""
    lines = text.split('\n')
    bullets = []
    for line in lines:
        line = line.strip()
        # Heuristic to find list items (bullets, dashes, stars, numbers)
        if line.startswith('•') or line.startswith('-') or line.startswith('*') or (len(line) > 2 and line[0].isdigit() and line[1] == '.'):
            # clean identifier
            content = line.lstrip('•-*0123456789. ').strip()
            if content:
                bullets.append(f"• {content}")
    
    # Fallback: if model produced text but no bullets, use the raw text but try to block generate headers
    if not bullets and text:
        # Simple cleanup if it's a paragraph
        return text 
        
    return "\n".join(bullets[:6]) # Enforce max 6 items


def load_accelerated_model():
    print("Initializing Model on GPU (Dual V100 Configuration)...")
    print(f"   Model: {MODEL_PATH}")
    print(f"   Batch Size: {BATCH_SIZE}")
    
    if not torch.cuda.is_available():
        print("CUDA not available! Acceleration features disabled.")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left" # Key for generation
        
        # V100 Optimization:
        # - Use float16 (V100 tensor cores are optimized for fp16)
        # - Use SDPA (PyTorch 2.0+ scaled dot product attention)
        # - Flash Attention 2 is NOT supported on V100 (requires Ampere+)
        model_kwargs = {
            "device_map": "auto",
            "trust_remote_code": True,
            "torch_dtype": torch.float16, 
            "attn_implementation": "sdpa"
        }

        print("   ⚡ Using SDPA (Scaled Dot Product Attention).")
        model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, **model_kwargs)
        model.eval()
        print("Model loaded.")
        return model, tokenizer
        
    except Exception as e:
        print(f"Critical Error loading model: {e}")
        # Fallback to standard 
        print("   Attempting fallback to standard settings...")
        try:
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_PATH, 
                device_map="auto", 
                torch_dtype=torch.float16,
                trust_remote_code=True
            )
            return model, tokenizer
        except Exception as e2:
             print(f"Fallback failed: {e2}")
             raise e2

def generate_batch(model, tokenizer, prompts: List[str], desc: str):
    """Generates responses with dynamic batch sizing for OOM protection."""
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
                    do_sample=True,    # Use sampling for more natural descriptive text
                    temperature=0.7,
                    top_p=0.9
                )
            
            # Decode
            input_tokens_len = inputs.input_ids.shape[1]
            generated_tokens = outputs[:, input_tokens_len:]
            decoded = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
            results.extend(decoded)
            
            i += len(batch_prompts)
            pbar.update(len(batch_prompts))
            
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                print("\nOOM even at batch size 1. Skipping this sample.")
                results.append("Error: OOM - Input likely too long")
                i += 1
                pbar.update(1)
                torch.cuda.empty_cache()
                continue
                
            batch_size = max(1, batch_size // 2)
            print(f"\nOOM. Reducing batch size to {batch_size}...")
            torch.cuda.empty_cache()
            # Loop will retry current 'i' with smaller batch
        except Exception as e:
            print(f"\nInference Error: {e}")
            # Try to salvage partial batch? No, just skip to avoid infinite loops if it's a model error
            results.extend(["Error: Inference Failed"] * len(batch_prompts))
            i += len(batch_prompts)
            pbar.update(len(batch_prompts))

            
    pbar.close()
    return results



if __name__ == "__main__":
    print("=== MetaDyGNN User Preference Extractor (2xV100 SDPA Optimized) ===")
    

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f" Output Directory: {OUTPUT_DIR}")
    

    model, tokenizer = load_accelerated_model()
    

    target_users = set(USER_RANGE)
    
    for domain in DOMAINS_TO_PROCESS:

        
        output_file = OUTPUT_DIR / f"{domain}_preferences.jsonl"
        if output_file.exists():
            
            continue

        data_map = load_user_data(domain, target_users)
        if not data_map:
            continue
            
        prompts = []
        user_order = []
        
        for uid, record in data_map.items():
            context = build_context_string(record)
            
            # Skip if absolutely no context (no QA, no conversation)
            if not context.strip():
                continue
                
            # Fill Template
            prompt_content = PROMPT_TEMPLATE.format(domain=domain, context=context)
            
            # Apply Chat Template
            formatted_prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt_content}], 
                tokenize=False, 
                add_generation_prompt=True
            )
            
            prompts.append(formatted_prompt)
            user_order.append(uid)
            
        if not prompts:
            print("No valid contexts generated for this domain.")
            continue
            

        print(f"Generating preferences (Users: {len(user_order)})...")
        raw_results = generate_batch(model, tokenizer, prompts, desc=f"Domain: {domain}")

        print(f"Saving to {output_file.name}...")
        with open(output_file, 'w', encoding='utf-8') as f:
            for uid, raw_text in zip(user_order, raw_results):
                clean_text = clean_model_output(raw_text)
                
                out_obj = {
                    "user_id": uid,
                    "domain": domain,
                    "preferences": clean_text,
                    # Optional: Include raw output for debugging if needed
                    # "raw_output": raw_text 
                }
                f.write(json.dumps(out_obj, ensure_ascii=False) + "\n")
                
    print("\n All domains processed successfully.")
    print(f"Find results in: {OUTPUT_DIR}")
