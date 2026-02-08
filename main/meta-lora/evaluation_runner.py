
import argparse
import json
import random
import os
import torch
import copy
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


from Config import Config
from SoftTokenManager import SoftTokenManager


def parse_args():
    parser = argparse.ArgumentParser(description="Unified Evaluation Pipeline for Meta-LoRA and Baselines")
    
    # --- Model Paths ---
    parser.add_argument("--base_model_path", type=str, required=True, help="Path to Llama-3-8B-Instruct")
    parser.add_argument("--adapter_path", type=str, default=None, help="Path to LoRA/Meta-LoRA adapter. If None, run Base Model.")
    parser.add_argument("--adapter_type", type=str, choices=["base", "sft", "meta"], default="base", help="Type of adapter for logic switching.")
    
    # --- Data Paths ---
    parser.add_argument("--data_dir", type=str, default="../data/25domain", help="Directory containing {domain}.jsonl")
    parser.add_argument("--global_pref_path", type=str, default="../data/v1_1250_global_preferences.jsonl")
    parser.add_argument("--transferred_pref_dir", type=str, default="../data/transferred_pref", help="Directory for similar user transfer prefs")
    parser.add_argument("--output_file", type=str, default="evaluation_results.jsonl", help="Output file path")

    # --- Experiment Settings ---
    parser.add_argument("--domains", type=str, nargs="+", default=["Animal"], help="List of domains to evaluate")
    parser.add_argument("--f_shot", type=int, default=3, help="Number of dialogue rounds to use as history/support set (0-10)")
    parser.add_argument("--user_limit", type=int, default=50, help="Number of users to sample per domain (ui)")
    
    # --- Prompt/Module Switches ---
    parser.add_argument("--use_soft_token", action="store_true", help="Whether to inject Soft Tokens")
    parser.add_argument("--use_global_pref", action="store_true", help="Whether to use Global Preference text")
    parser.add_argument("--use_transferred_pref", action="store_true", help="Whether to use Transferred Preference text")
    
    # --- Meta-Learning Specific ---
    parser.add_argument("--do_tta", action="store_true", help="Perform Test-Time Adaptation (Gradient Update) before inference. Default True for meta type.")
    parser.add_argument("--tta_steps", type=int, default=5)
    parser.add_argument("--tta_lr", type=float, default=5e-5)

    return parser.parse_args()


def load_prefs(global_path, transfer_dir, domains):
    """Pre-load all preferences into memory for fast access."""
    g_prefs = {}
    if os.path.exists(global_path):
        with open(global_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    g_prefs[str(obj['user_id'])] = obj.get('profile', obj.get('generated_preference', ''))
                except: pass
    
    t_prefs = {} # {domain: {user_id: text}}
    if os.path.exists(transfer_dir):
        for d in domains:
            t_path = os.path.join(transfer_dir, f"{d}_transferred_prefs.jsonl")
            if os.path.exists(t_path):
                t_prefs[d] = {}
                with open(t_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        try:
                            obj = json.loads(line)
                            t_prefs[d][str(obj['user_id'])] = obj.get('inferred_preferences', '')
                        except: pass
    return g_prefs, t_prefs

def get_domain_data(data_dir, domain, user_limit, f_shot):
    """
    Load users from domain, sample {user_limit} users who have QA data.
    Return list of formulated test cases.
    """
    file_path = os.path.join(data_dir, f"{domain}.jsonl")
    if not os.path.exists(file_path):
        print(f"Warning: Data for {domain} not found.")
        return []

    users = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            try: users.append(json.loads(line))
            except: pass
            
    # Filter valid
    valid_users = [u for u in users if u.get('qa') and len(u['qa']) > 0]
    
    if len(valid_users) > user_limit:
        chosen_users = random.sample(valid_users, user_limit)
    else:
        chosen_users = valid_users
        
    test_cases = []
    for u in chosen_users:
        uid = str(u['user_id'])

        history = u.get('dialogues', [{}])[0].get('conversation', [])

        if f_shot > 0:
            hist_len = len(history)
            take_len = min(hist_len, f_shot * 2) 

            truncated_history = history[-take_len:]
        else:
            truncated_history = []
            
        for qa_item in u['qa']:
            test_cases.append({
                "domain": domain,
                "user_id": uid,
                "history": truncated_history,
                "question": qa_item['question'],
                "ground_truth": qa_item['personalized_answer']
            })
            break # Single User Single Case for faster eval
            
    return test_cases



def build_prompt(system_prompt, history, query):
    """Construct Llama-3 standard prompt."""
    full_prompt = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
    full_prompt += system_prompt
    
    for turn in history:
        role = "user" if turn['speaker'] == "user" or turn['speaker'] == "human" else "assistant"
        full_prompt += f"<|start_header_id|>{role}<|end_header_id|>\n\n{turn['text']}<|eot_id|>"
        
    full_prompt += f"<|start_header_id|>user<|end_header_id|>\n\n{query}<|eot_id|>"
    full_prompt += f"<|start_header_id|>assistant<|end_header_id|>\n\n"
    return full_prompt

def build_pure_text_for_training(system_prompt, history):
    """
    Construct text for Causal LM training (TTA).
    System + History (Assistant responses are targets)
    """

    return build_prompt(system_prompt, history, "")[:-len("<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")]



def perform_tta(model, tokenizer, config_tta, prompt_text, soft_token, device):
    """
    Test-Time Adaptation: Update LoRA weights based on prompt_text (History).
    Return: A specific adapter state is modified in-place (Peft handles this).
    NOTE: To avoid contaminating other users, we must RESTORE model after inference
    or use `peft`'s adapter switching. For simplicity here:
    We assume sequential processing. We update, generate, then RESTORE.
    """
    # 1. Backup state dict (Only LoRA params) to RAM
    # Deepcopying the whole model is slow. We only backup trainable params.
    org_state = {k: v.cpu().clone() for k, v in model.named_parameters() if v.requires_grad}
    
    model.train()
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=config_tta['lr'])
    
    # Prepare Input
    inputs = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=1024).to(device)
    input_ids = inputs.input_ids
    labels = input_ids.clone()
    
    # Injection
    input_embeds_base = model.get_input_embeddings()(input_ids)
    if soft_token is not None:
        inputs_embeds = torch.cat([soft_token, input_embeds_base], dim=1)
        # Pad label -100 for soft token
        prefix = torch.full((1, 1), -100, dtype=torch.long, device=device)
        labels = torch.cat([prefix, labels], dim=1)
    else:
        inputs_embeds = input_embeds_base

    # Update Loop
    for _ in range(config_tta['steps']):
        optimizer.zero_grad()
        outputs = model(inputs_embeds=inputs_embeds, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        
    model.eval()
    return org_state 

def restore_model(model, org_state):
    """Restore original LoRA weights."""
    with torch.no_grad():
        for k, v in model.named_parameters():
            if k in org_state:
                v.copy_(org_state[k].to(v.device))



def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "npu" if hasattr(torch, 'npu') else "cpu"
    print(f"Running Evaluation on {device} | Type: {args.adapter_type}")

    # --- 1. Load Resources ---
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_path)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    
    # Load Model
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model_path,
        torch_dtype=torch.float16,
        device_map=device
    )
    
    model = base_model
    if args.adapter_path and args.adapter_path.lower() != "none":
        print(f"Loading Adapter from {args.adapter_path}")
        model = PeftModel.from_pretrained(base_model, args.adapter_path)
        
    # Load Soft Token Manager
    token_manager = None
    if args.use_soft_token:
        # Create a dummy config object for SoftTokenManager
        class MockConfig:
            device = device
            adapter_model_path = "../data/multidomain_adapter_llama"
            domain_emb_path = "../data/domain_embeddings_256.pt" # Adjust paths as needed
            use_domain_soft_token = True
            use_domain_attention = True
            domain_top_k = 3
        
        # We assume SoftTokenManager is imported
        tk_cfg = MockConfig()
        token_manager = SoftTokenManager(tk_cfg, llama_embed_dim=model.config.hidden_size)

    # Load Prefs
    g_prefs, t_prefs = load_prefs(args.global_pref_path, args.transferred_pref_dir, args.domains)

    # --- 2. Prepare Data ---
    all_cases = []
    print("Collecting test cases...")
    for dom in args.domains:
        cases = get_domain_data(args.data_dir, dom, args.user_limit, args.f_shot)
        all_cases.extend(cases)
    print(f"Total Test Cases: {len(all_cases)}")

    # --- 3. Evaluate Loop ---
    f_out = open(args.output_file, 'w', encoding='utf-8')
    
    # Activate TTA logic if meta-lora or requested
    should_tta = args.do_tta or (args.adapter_type == "meta")
    
    # Set trainable params for TTA efficiency (Only LoRA)
    if should_tta and isinstance(model, PeftModel):
        for name, param in model.named_parameters():
            if "lora" in name: param.requires_grad = True
            else: param.requires_grad = False
    
    model.eval()
    
    for case in tqdm(all_cases):
        dom = case['domain']
        uid = case['user_id']
        
        # A. Prepare Context
        sys_p = "You are a personalized AI assistant. Answer the user query based on their history and preferences."
        # Inject Prefs
        prefs_text = []
        if args.use_global_pref and uid in g_prefs:
            prefs_text.append(f"Global Profile: {g_prefs[uid]}")
        if args.use_transferred_pref and dom in t_prefs and uid in t_prefs[dom]:
            prefs_text.append(f"Inferred Prefs: {t_prefs[dom][uid]}")
            
        if prefs_text:
            sys_p += " User Info: " + " ".join(prefs_text)
            
        # B. Prepare Soft Token
        soft_token = None
        if token_manager:
            soft_token = token_manager.get_domain_soft_token(dom)
            
        # C. Construct Prompt
        # Inference Prompt
        final_prompt = build_prompt(sys_p, case['history'], case['question'])
        
        # D. Test-Time Adaptation
        org_weights = None
        if should_tta and len(case['history']) > 0:
            # Training Text (History Only)
            train_text = build_pure_text_for_training(sys_p, case['history'])
            if len(train_text) > 10: # Ensure valid length
                # Perform TTA and get backup
                tta_cfg = {'lr': args.tta_lr, 'steps': args.tta_steps}
                org_weights = perform_tta(model, tokenizer, tta_cfg, train_text, soft_token, device)

        # E. Generation
        inputs = tokenizer(final_prompt, return_tensors="pt").to(device)
        input_ids = inputs.input_ids
        
        # Injection
        input_embeds_base = model.get_input_embeddings()(input_ids)
        if soft_token is not None:
            inputs_embeds = torch.cat([soft_token, input_embeds_base], dim=1)
        else:
            inputs_embeds = input_embeds_base
            
        with torch.no_grad():
            outputs = model.generate(
                inputs_embeds=inputs_embeds,
                max_new_tokens=200, 
                do_sample=False, # Use Greedy for reproducible eval
                pad_token_id=tokenizer.eos_token_id
            )
            
        gen_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # F. Restore Params
        if org_weights:
            restore_model(model, org_weights)
            
        # G. Save Result
        res_record = {
            "domain": dom,
            "user_id": uid,
            "question": case['question'],
            "ground_truth": case['ground_truth'],
            "model_response": gen_text,
            "config": {
                "f_shot": args.f_shot,
                "model": args.adapter_path,
                "tta": should_tta
            }
        }
        f_out.write(json.dumps(res_record, ensure_ascii=False) + "\n")
        f_out.flush()

    f_out.close()
    print(f"Done. Results saved to {args.output_file}")

if __name__ == "__main__":
    main()
