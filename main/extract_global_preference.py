import os
import json
import torch
import torch.multiprocessing as mp
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
import math


MODEL_PATH = "/data/llama3-8b-instruct" 

# Dataset Configuration
DATA_DIR = "25domain" 
OUTPUT_FILE = "global_preferences.jsonl"
NUM_GPUS = 2


BATCH_SIZE = 16 

# Llama 3 has 8k context. We reserve space for generation.
MAX_INPUT_TOKENS = 7500 
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.1

# Source Domains
SOURCE_DOMAINS = [
    "Major", "Self-improvement", "Social_Media", "Family", "Forms_of_Living",
    "Technology", "Environment", "Electronics", "Religion", "Art"
]

def get_domain_file_path(base_dir, domain):
    """Handles filename variations (spaces vs underscores)."""
    variations = [
        domain,
        domain.replace(' ', '_'),
        domain.replace('_', ' ')
    ]
    for v in variations:
        path = os.path.join(base_dir, f"{v}.jsonl")
        if os.path.exists(path): return path
    return None

def load_user_data(user_range=range(1250)):
    """Loads and aggregates QA pairs for all users across source domains."""
    print("Loading data from domains...")
    user_data = {uid: [] for uid in user_range}
    
    for domain in SOURCE_DOMAINS:
        fpath = get_domain_file_path(DATA_DIR, domain)
        if not fpath:
        
            continue
            
        try:
            with open(fpath, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        entry = json.loads(line)
                        uid = entry.get('user_id')
                        if uid in user_data and 'qa' in entry:
                            for qa in entry['qa']:
                                user_data[uid].append({
                                    'domain': domain,
                                    'question': qa.get('question', ''),
                                    'personalized_answer': qa.get('personalized_answer', ''),
                                    'general_answer': qa.get('general_answer', '')
                                })
                    except json.JSONDecodeError:
                        continue
        except Exception as e:
            print(f"Error reading {fpath}: {e}")
            
    return user_data

import re

def construct_prompt(qa_list):
    """Constructs the prompt for the LLM."""
    if not qa_list:
        return None

    history_text = ""
    for item in qa_list:
        history_text += f"---\nDomain: {item['domain']}\n"
        history_text += f"Question: {item['question']}\n"
        history_text += f"Personalized Answer: {item['personalized_answer']}\n"
        history_text += f"General Answer: {item['general_answer']}\n"

    prompt = f"""You are an Expert User Analyst.
Your goal is to extract a user's **Global Preference** by analyzing their interaction history across multiple domains.

### Task
Compare the "Personalized Answer" with the "General Answer" to identify what makes the response specifically tailored to this user.
**CRITICAL**: You must ABSTRACT specific facts into **Domain-Agnostic Preferences**.
- *BAD*: "User likes growing tomatoes." (Too specific)
- *GOOD*: "User enjoys hands-on, nature-related hobbies and sustainable practices." (Transferable to other domains)

### Output Sections
1. **[GP_CORE]**: Stable, long-term conceptual preferences (Core Values, Communication Style, Logical Depth). 
    - *Example*: "Values data-driven evidence over anecdotal advice."
    - *Example*: "Prefers empathetic, supportive tonality."
2. **[GP_FLEX]**: Adaptable, context-dependent preferences (Triggers, Conditions).
    - *Example*: "Appreciates humor only in casual contexts, strictly formal otherwise."

### Format
Strictly follow this text format (NO JSON). Use a bullet point '·' for each item and end with a semicolon ';'.

[GP_CORE]
· Abstract preference 1;
· Abstract preference 2;

[GP_FLEX]
· Specific trigger or condition 1;
· Specific trigger or condition 2;

### Input Data
{history_text}

### Analysis (Output ONLY the formatted response):
"""
    return prompt

def process_chunk(gpu_id, user_ids, all_data):
    """Process a chunk of users on a specific GPU using Batch Inference."""
    try:
        device = torch.device(f"cuda:{gpu_id}")
        
        # Load tokensizer and model
        try:
            tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
            # CRITICAL for batch generation: padding side MUST be left
            tokenizer.padding_side = "left"
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
                
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_PATH,
                torch_dtype=torch.float16,
                attn_implementation="sdpa", # Highly recommended for V100/A100 speedup
                device_map=device
            )
            model.eval()
        except Exception as e:
            print(f"GPU {gpu_id}: Error loading model ({e}). Check MODEL_PATH.")
            return []

        results = []
        
        # Batch processing loop
        # Use tqdm for progress tracking
        pbar = tqdm(total=len(user_ids), desc=f"GPU {gpu_id}", position=gpu_id, unit="user")

        for i in range(0, len(user_ids), BATCH_SIZE):
            batch_uids = user_ids[i : i + BATCH_SIZE]
            
            # Prepare batch prompts
            batch_prompts = []
            valid_indices = [] # Track which indices in the batch are actually valid
            
            for idx, uid in enumerate(batch_uids):
                qa_list = all_data.get(uid, [])
                if not qa_list:
                    # Handle users with no data gracefully
                    results.append({"user_id": uid, "GP_CORE": "N/A", "GP_FLEX": "N/A"})
                    continue
                
                prompt_content = construct_prompt(qa_list)
                
                # Apply chat template
                try:
                    messages = [{"role": "user", "content": prompt_content}]
                    input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                except:
                    input_text = prompt_content # Fallback
                
                batch_prompts.append(input_text)
                valid_indices.append(idx)

            if not batch_prompts:
                pbar.update(len(batch_uids))
                continue

            # Tokenize batch
            inputs = tokenizer(
                batch_prompts, 
                return_tensors="pt", 
                padding=True, 
                truncation=True, 
                max_length=MAX_INPUT_TOKENS
            ).to(device)
            
            # Generate
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    temperature=TEMPERATURE,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id
                )
            
            # Slice the Output to remove input tokens (Prompt)
            # outputs shape: [batch_size, input_len + new_token_len]
            # We only want the new tokens. Slicing from inputs.input_ids.shape[1] works for left-padded batches.
            new_tokens = outputs[:, inputs.input_ids.shape[1]:]  
            decoded_outputs = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            
            for local_idx, output_text in enumerate(decoded_outputs):
                gp_core = ""
                gp_flex = ""
                
                try:
                    
                    core_match = re.search(r"\[GP_CORE\](.*?)(?=\[GP_FLEX\]|$)", output_text, re.DOTALL | re.IGNORECASE)
                    if core_match:
                        raw_core = core_match.group(1).strip()
                        # Clean up 'assistant' label if it leaked
                        gp_core = raw_core
                    
                    
                    flex_match = re.search(r"\[GP_FLEX\](.*)", output_text, re.DOTALL | re.IGNORECASE)
                    if flex_match:
                        raw_flex = flex_match.group(1).strip()
                        gp_flex = raw_flex

                    if not gp_core and not gp_flex:
                        # Fallback: Just save raw text to inspect later if parsing fails
                        gp_core = "PARSE_FAILED"
                        gp_flex = output_text 

                except Exception as e:
                     gp_core = f"ERROR: {str(e)}"
                     gp_flex = output_text

                # Map back to UID
                original_uid = batch_uids[valid_indices[local_idx]]
                
                results.append({
                    "user_id": original_uid,
                    "GP_CORE": gp_core,
                    "GP_FLEX": gp_flex
                })

            pbar.update(len(batch_uids))
            
        pbar.close()
        return results

    except Exception as e:
        print(f"Critical error on GPU {gpu_id}: {e}")
        return []

def main():
    # Setup for multiprocessing
    mp.set_start_method('spawn', force=True)
    

    all_data = load_user_data()
    all_user_ids = list(range(1250))
    
    chunk_size = math.ceil(len(all_user_ids) / NUM_GPUS)
    chunks = [all_user_ids[i:i + chunk_size] for i in range(0, len(all_user_ids), chunk_size)]
    
    if len(chunks) > NUM_GPUS:
        # Just in case rounding creates an extra small chunk, merge it
        chunks[NUM_GPUS-1].extend(chunks[NUM_GPUS])
        chunks = chunks[:NUM_GPUS]

    print(f"Distributing work across {NUM_GPUS} GPUs...")
    print(f"Configuration: BATCH_SIZE={BATCH_SIZE}, MAX_INPUT={MAX_INPUT_TOKENS}, FP16=True")
    
    with mp.Pool(processes=NUM_GPUS) as pool:
        async_results = []
        for i in range(NUM_GPUS):
            # If a chunk is empty (e.g. less users than GPUs), handle safely
            if i < len(chunks):
                res = pool.apply_async(process_chunk, (i, chunks[i], all_data))
                async_results.append(res)
        
        final_results = []
        for res in async_results:
            final_results.extend(res.get())

    final_results.sort(key=lambda x: x['user_id'])
    
    os.makedirs(os.path.dirname(OUTPUT_FILE) if os.path.dirname(OUTPUT_FILE) else '.', exist_ok=True)
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for entry in final_results:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            
    print(f"\nCompleted! Global preferences for {len(final_results)} users saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
