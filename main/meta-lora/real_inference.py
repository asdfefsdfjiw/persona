
import torch
import json
import random
import os
import copy
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

from Config import Config
from SoftTokenManager import SoftTokenManager


def load_one_animal_user(data_dir, global_pref_path):
    """
    Specifically load ONE user from Animal.jsonl to verify the model.
    Must have both Global Pref, Dialogues(Support), and QA(Query).
    """
    domain = "Animal"
    file_path = f"{data_dir}/{domain}.jsonl"
    
    print(f"[Data] Loading random user from {file_path}...")
    
    users = []
    if os.path.exists(file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    users.append(json.loads(line))
                except:
                    pass
    else:
        print(f"Error: {file_path} not found.")
        return None, None
            
    # Load Global Prefs
    global_prefs = {}
    if os.path.exists(global_pref_path):
        with open(global_pref_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    uid = obj.get('user_id')
                    text = obj.get('generated_preference', obj.get('preference', ''))
                    if uid:
                        global_prefs[str(uid)] = text
                except:
                    pass
    else:
        print(f"Error: {global_pref_path} not found.")

    # Filter Valid Users (Must have pref, chat, qa)
    valid_users = [u for u in users if 
                str(u['user_id']) in global_prefs and 
                len(u.get('dialogues', [])) > 0 and 
                len(u.get('qa', [])) > 0]
                
    if not valid_users:
        raise ValueError("No valid users found with global prefs and dialogue history!")
        
    target_user = random.choice(valid_users)
    user_pref = global_prefs[str(target_user['user_id'])]
    
    print(f"[Data] Selected User ID: {target_user['user_id']}")
    print(f"[Data] Global Preference: {user_pref[:100]}...")
    
    return target_user, user_pref

def construct_prompt(system_text, chat_history_dicts, query_text):
    """
    Ref: LLMTaskLoader_format_history
    Constucts standard Llama 3 Instruct Prompt
    """

    full_prompt = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
    full_prompt += system_text
    

    for turn in chat_history_dicts:
        role = turn['speaker']
        content = turn['text']
        if role == 'human': role = 'user' # map human -> user
        
        full_prompt += f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>"
        

    if query_text:
        full_prompt += f"<|start_header_id|>user<|end_header_id|>\n\n{query_text}<|eot_id|>"
        full_prompt += f"<|start_header_id|>assistant<|end_header_id|>\n\n"
    
    return full_prompt

def adapt_model(model, tokenizer, support_text, soft_token, device, lr=1e-4, steps=5):

    print(f"\n[Adaptation] Starting fine-tuning on support history ({steps} steps)...")
    

    model.train()

    for name, param in model.named_parameters():
        param.requires_grad = False

    trainable_params = []
    for name, param in model.named_parameters():
        if "lora" in name:
            param.requires_grad = True
            trainable_params.append(param)
            
    if not trainable_params:
        print("Warning: No LoRA params found. Skip adaptation.")
        return

    optimizer = torch.optim.SGD(trainable_params, lr=lr)
    

    inputs = tokenizer(support_text, return_tensors="pt", truncation=True, max_length=1024).to(device)
    input_ids = inputs.input_ids

    
    input_embeds_base = model.get_input_embeddings()(input_ids)
    
    if soft_token is not None:
        # soft_token: [1, 1, 4096]
        # input_embeds_base: [1, L, 4096]
        # inputs_embeds: [1, 1+L, 4096]
        inputs_embeds = torch.cat([soft_token, input_embeds_base], dim=1)
        

        labels = input_ids.clone()
        prefix_labels = torch.full((1, 1), -100, dtype=torch.long, device=device)
        labels = torch.cat([prefix_labels, labels], dim=1)
    else:
        inputs_embeds = input_embeds_base
        labels = input_ids.clone()
    

    for i in range(steps):
        optimizer.zero_grad()
        outputs = model(inputs_embeds=inputs_embeds, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        print(f"  Step {i+1}: Loss = {loss.item():.4f}")
        
    model.eval()
    print("[Adaptation] Done.")

def main():

    cfg = Config()
    device = cfg.device

    print(f"\n[Init] Setting up Inference Engine on {device}...")


    print(f"[Init] Loading Base Model: {cfg.base_model_path}")
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load Base Model
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model_path,
        torch_dtype=torch.float16,
        device_map=device
    )


    meta_lora_path = f"{cfg.output_dir}/epoch_8" 
    print(f"[Init] Loading Meta-LoRA Checkpoint: {meta_lora_path}")
    
    if not os.path.exists(meta_lora_path):
        print(f"Error: Checkpoint {meta_lora_path} does not exist!")
        return

    model = PeftModel.from_pretrained(base_model, meta_lora_path)


    token_manager = SoftTokenManager(cfg, llama_embed_dim=base_model.config.hidden_size)

    # --- Step 1: Prepare Data ---
    try:
        user_obj, user_level_pref = load_one_animal_user(cfg.data_dir, cfg.global_pref_path)
    except Exception as e:
        print(f"Error loading data: {e}")
        return
        
    if not user_obj: return

    target_domain = "Animal"

    sys_instruction = "You are a personalized AI assistant."
    if cfg.use_global_pref:
        sys_instruction += f" User Profile: {user_level_pref}"
    sys_instruction += f" Current Domain: {target_domain}."
    
    # Support Set (History) for Adaptation
    history = user_obj['dialogues'][0]['conversation']
    support_history = history[:6] if len(history) >=6 else history 
    
    # Query (Target Question)
    test_qa = random.choice(user_obj['qa'])
    query_text = test_qa['question']
    ground_truth = test_qa['personalized_answer']
    

    final_prompt_text = construct_prompt(sys_instruction, support_history, query_text)
    
    print("\n" + "="*40)
    print("TEST CASE:")
    print(f"Domain: {target_domain}")
    print(f"Query: {query_text}")
    print("="*40)
    
    # --- Step 2: Get Soft Token ---
    soft_token = token_manager.get_domain_soft_token(target_domain) # [1, 1, 4096]
    

    def generate_response(model_curr, prompt_text, s_token):
        inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
        input_ids = inputs.input_ids
        word_embeds = model_curr.get_input_embeddings()(input_ids)
        
        if s_token is not None:
            input_embeds = torch.cat([s_token, word_embeds], dim=1)
        else:
            input_embeds = word_embeds
            
        with torch.no_grad():
            outputs = model_curr.generate(
                inputs_embeds=input_embeds,
                max_new_tokens=100,
                do_sample=True,
                temperature=0.6,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id
            )
        return tokenizer.decode(outputs[0], skip_special_tokens=True)

    # --- Step 3: Zero-Shot Inference (Meta-LoRA Initial) ---
    print("\n>>> [Phase 1] Meta-LoRA Generation (Before Adaptation)...")
    res_before = generate_response(model, final_prompt_text, soft_token)
    print("\n[AI Response - Before]:")
    print(res_before.strip())
    
    # --- Step 4: Test-Time Adaptation ---
    print("\n" + "-"*40)
    print(f"[Phase 2] Performing {len(support_history)} turns Adaptation...")
    print("-"*40)
    

    support_prompt_text = construct_prompt(sys_instruction, support_history, "")
    
    adapt_model(model, tokenizer, support_prompt_text, soft_token, device, lr=5e-5, steps=5)
    
    # --- Step 5: Post-Adaptation Inference ---
    print("\n>>> [Phase 3] Meta-LoRA Generation (After Adaptation)...")
    res_after = generate_response(model, final_prompt_text, soft_token)
    
    print("\n[AI Response - After]:")
    print(res_after.strip())
    
    print("\n[Ground Truth]:")
    print(ground_truth.strip())
    
if __name__ == "__main__":
    main()
