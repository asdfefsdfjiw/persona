
import torch
import json
import random
import os
import sys
import argparse
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel, LoraConfig

# Ensure we can import from local modules
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from Config import Config
from SoftTokenManager import SoftTokenManager

def construct_structured_prompt(domain, user_profile, transferred_pref, history, question):
    """
    Constructs a sophisticated system prompt using Llama 3 special tokens and 
    Modular Structured Prompting technique efficiently.
    """
    parts = []
    
    #  Base Header
    parts.append("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n")
    
    # Role Definition
    parts.append(f"# Role & Context\nYou are a personalized AI assistant specialized in the \"{domain}\" domain. Use the user's profile and domain knowledge to answer.")

    # Global Preference (User's General Profile)
    if user_profile:
        parts.append(f"\n# User Profile (Global)\nThe user has the following core values and behavioral preferences:\n{user_profile}")

    # Transferred Preference (Community Knowledge)
    if transferred_pref:
        parts.append(f"\n# Community Context (Collaborative Transfer)\nSimilar users in this domain ({domain}) tend to be interested in:\n{transferred_pref}")

    # Domain Knowledge Injection Note
    parts.append(f"\n# Domain Knowledge Injection\n(Internal Note: Domain-specific Soft-Tokens have been injected into your embedding space to provide expert knowledge about {domain}.)")

    parts.append("<|eot_id|>")
    

    for turn in history[-3:]: 
        role = "user" if turn['speaker'] == "human" else turn['speaker']
        content = turn['text']
        parts.append(f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>")


    parts.append(f"<|start_header_id|>user<|end_header_id|>\n\n{question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
    
    return "".join(parts)


def generate_response_safe(model, tokenizer, prompt_str, soft_token, device, max_new_tokens=128):
    inputs = tokenizer(prompt_str, return_tensors="pt")
    input_ids = inputs.input_ids.to(device)
    attention_mask = inputs.attention_mask.to(device)
    

    inputs_embeds = model.get_input_embeddings()(input_ids)
    
    # Inject Soft Token at the beginning if provided
    if soft_token is not None:

        if soft_token.dtype != inputs_embeds.dtype:
            soft_token = soft_token.to(dtype=inputs_embeds.dtype)
            
        # Concatenate: [1, 1+SeqLen, Dim]
        inputs_embeds = torch.cat([soft_token, inputs_embeds], dim=1)
        
        # Extend Attention Mask
        prefix_mask = torch.ones((1, soft_token.shape[1]), device=device, dtype=attention_mask.dtype)
        attention_mask = torch.cat([prefix_mask, attention_mask], dim=1)

    try:
        with torch.no_grad():
            outputs = model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.6,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        # Decode response
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response
    except Exception as e:
        return f"Generation Error: {e}"


def load_tasks_for_domain(data_dir, domain, global_pref_path, transferred_pref_dir):
    """
    Load all valid tasks (QA pairs) for a specific domain.
    """
    file_path = os.path.join(data_dir, f"{domain}.jsonl")
    print(f"[Data] Accessing: {file_path}")
    
    # 1. Load Global Prefs
    g_prefs = {}
    if os.path.exists(global_pref_path):
        try:
            with open(global_pref_path, 'r', encoding='utf-8') as f:
                for line in f:
                    p = json.loads(line)
                    uid = str(p.get('user_id'))
                    # Text construction
                    if 'GP_CORE' in p and 'GP_FLEX' in p:
                        text = f"Core: {p['GP_CORE'].strip()} Flex: {p['GP_FLEX'].strip()}"
                    else:
                        text = p.get('generated_preference', p.get('preference', '')).strip()
                    if text: g_prefs[uid] = text
        except Exception as e:
            print(f"Warning loading global prefs: {e}")

    # Load Transferred Prefs
    t_prefs = {}
    if os.path.exists(transferred_pref_dir):
        t_file = os.path.join(transferred_pref_dir, f"{domain}_transferred_preferences.jsonl")
        if os.path.exists(t_file):
            try:
                with open(t_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        p = json.loads(line)
                        uid = str(p.get('user_id'))
                        text = p.get('inferred_preferences', '').strip()
                        if text: t_prefs[uid] = text
            except Exception as e:
                print(f"Warning loading transferred prefs: {e}")

    # Load Users
    tasks = []
    if os.path.exists(file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    u = json.loads(line)
                    uid = str(u.get('user_id'))
                    
                    if u.get('qa') and u.get('dialogues'):
                        # Process 1 QA per user
                        qa = u['qa'][0]
                        history = u['dialogues'][0]['conversation']
                        
                        tasks.append({
                            "user_id": uid,
                            "domain": domain,
                            "question": qa['question'],
                            "truth": qa['personalized_answer'],
                            "history": history,
                            "global_pref": g_prefs.get(uid, ""),
                            "transferred_pref": t_prefs.get(uid, "")
                        })
                except: pass
    else:
        print(f"Error: Data file {file_path} not found.")

    return tasks

def main():
    parser = argparse.ArgumentParser(description="Configurable Meta-LoRA Inference")
    parser.add_argument("--domain", type=str, default="Major", help="Target domain")
    parser.add_argument("--limit", type=int, default=-1, help="Max users to process (-1 for all)")
    parser.add_argument("--display_limit", type=int, default=5, help="Number of results to print to console")
    parser.add_argument("--output_file", type=str, default="inference_results_major.jsonl", help="Output JSONL path")
    
    # Check if arguments are passed, otherwise use defaults/env
    if len(sys.argv) == 1:
        # Default run behavior
        args = parser.parse_args([])
    else:
        args = parser.parse_args()

    print(f"=== [Inference] Domain: {args.domain} ===")

    cfg = Config()
    
    possible_ckpts = [
        os.path.join(cfg.output_dir, "epoch_20"),
        os.path.join(cfg.output_dir, "epoch_10"),
        cfg.output_dir
    ]
    adapter_path = None
    for p in possible_ckpts:
        if os.path.exists(os.path.join(p, "adapter_config.json")):
            adapter_path = p
            break
            
    if not adapter_path:
        print(f"Error: Could not find valid LoRA checkpoint in {cfg.output_dir}")
        return # Cannot proceed
        
    print(f"Model: {cfg.base_model_path}")
    print(f"Adapter: {adapter_path}")
    print(f"Device: {cfg.device}")

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model_path)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model_path,
        torch_dtype=dtype,
        device_map=cfg.device
    )
    
    # Load LoRA
    try:
        config_file = os.path.join(adapter_path, "adapter_config.json")
        if os.path.exists(config_file):
            with open(config_file, 'r') as f:
                raw_config = json.load(f)
            unsupported = ['alora_invocation_tokens']
            clean_config_dict = {k: v for k, v in raw_config.items() if k not in unsupported}
            peft_config = LoraConfig(**clean_config_dict)
            model = PeftModel.from_pretrained(base_model, adapter_path, config=peft_config)
            print("✓ LoRA Adapter loaded.")
        else:
            model = PeftModel.from_pretrained(base_model, adapter_path)
    except Exception as e:
        print(f"Failed to load LoRA: {e}")
        return

    model.eval()

    cfg.domain_hidden_size = 256 
    cfg.domain_feature_dim = 256
    token_manager = SoftTokenManager(cfg, llama_embed_dim=base_model.config.hidden_size)
    
    print(f"\n[Fusion] Generating Soft-Token for '{args.domain}'...")
    soft_token, info = token_manager.get_domain_soft_token(args.domain, return_info=True)
    
    if soft_token is not None:
        soft_token = soft_token.to(dtype=dtype)
        # Log Neighbors (Requested Feature)
        neighbors = info.get('neighbors', [])
        print(f"✓ Soft-Token Ready. Fusion Info:")
        print(f"   Target: {args.domain}")
        print(f"   Neighbors (Similarity > {cfg.domain_threshold}):")
        if neighbors:
            for n in neighbors:
                # [Fix] Use 'similarity' key from SoftTokenManager, not 'score'
                val = n.get('similarity', n.get('score', 0.0))
                print(f"    - {n['name']}: {val:.4f}")
        else:
            print("    - None (Using Self-Attention only)")
    else:
        print("⚠ Soft-Token generation failed.")

    tasks = load_tasks_for_domain(cfg.data_dir, args.domain, cfg.global_pref_path, cfg.transferred_pref_dir)
    print(f"Loaded {len(tasks)} users.")
    if args.limit > 0:
        tasks = tasks[:args.limit]
        print(f"Limiting to {args.limit} tasks.")

    results = []
    print("\nStarting Inference...")
    
    # Using tqdm if available, else simple loop
    iterator = tqdm(tasks, desc="Generating") if 'tqdm' in sys.modules else tasks
    
    for i, task in enumerate(iterator):
        prompt = construct_structured_prompt(
            args.domain, task['global_pref'], task['transferred_pref'], 
            task['history'], task['question']
        )
        
        response = generate_response_safe(model, tokenizer, prompt, soft_token, cfg.device)
        
        # Display Top N (Requested Feature)
        if i < args.display_limit:
            print(f"\n--- Result {i+1} (User {task['user_id']}) ---")
            print(f"Q: {task['question']}")
            print(f"A(Model): {response}")
            print(f"A(Truth): {task['truth']}")
        
        # Save Result Format (Requested Feature)
        results.append({
            "user_id": int(task['user_id']) if task['user_id'].isdigit() else task['user_id'],
            "domain": args.domain,
            "question": task['question'],
            "model_response": response,
            "personalized_answer": task['truth']
        })

    out_path = args.output_file
    print(f"\nSaving {len(results)} results to {out_path}...")
    with open(out_path, 'w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("Done.")

if __name__ == "__main__":
    main()
