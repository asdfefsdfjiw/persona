import argparse
import json
import os
import sys
import torch
import copy
import logging
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel, LoraConfig

# ==============================================================================
# Path Fix & Imports from meta-lora
# ==============================================================================
current_dir = os.path.dirname(os.path.abspath(__file__))
meta_lora_path = os.path.join(current_dir, '../meta-lora')
if meta_lora_path not in sys.path:
    sys.path.append(meta_lora_path)

try:
    from SoftTokenManager import SoftTokenManager
    print("[Success] Imported SoftTokenManager from meta-lora.")
except ImportError as e:
    print(f"[Warning] Failed to import SoftTokenManager: {e}")
    SoftTokenManager = None

# Try importing torch_npu for NPU support (Ascend)
try:
    import torch_npu
    from torch_npu.contrib import transfer_to_npu
except ImportError:
    pass

# Setup Logging
def setup_logger(log_file):
    logger = logging.getLogger("EvalRunner")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    
    # File Handler
    fh = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    
    # Console Handler
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    return logger

def parse_args():
    parser = argparse.ArgumentParser(description="Standalone Evaluation Runner for Meta-LoRA")
    
    # Model Arguments
    parser.add_argument("--base_model_path", type=str, required=True, help="Path to the base model")
    parser.add_argument("--lora_path", type=str, default=None, help="Path to LoRA adapter")
    
    # Data Arguments
    parser.add_argument("--data_dir", type=str, default="data/25domain", help="Path to domain data directory")
    parser.add_argument("--domains", type=str, nargs="+", default=["Family"], help="Domains to evaluate")
    parser.add_argument("--output_file", type=str, default="generation_results.jsonl", help="Output file path")
    parser.add_argument("--log_file", type=str, default="evaluation.log", help="Log file path")
    
    # Soft Token Arguments (New)
    parser.add_argument("--domain_emb_path", type=str, default="Soft-token/domain_embeddings_paper_kw.pt", help="Path to domain embeddings pt file")
    parser.add_argument("--projector_path", type=str, default="Soft-token/checkpoints/multidomain_adapter_stage1_llama_v3", help="Path to projector checkpoint folder")
    
    # Prompt Augmentation
    parser.add_argument("--use_global_pref", action="store_true", help="Include Global Preferences")
    parser.add_argument("--global_pref_path", type=str, default=None, help="Path to global preference file")
    parser.add_argument("--use_transferred_pref", action="store_true", help="Include Transferred Preferences")
    parser.add_argument("--transferred_pref_dir", type=str, default=None, help="Directory containing transferred prefs")
    
    # Generation Arguments
    parser.add_argument("--few_shot", type=int, default=3, help="Number of history turns")
    parser.add_argument("--max_new_tokens", type=int, default=200, help="Max tokens to generate")
    parser.add_argument("--batch_size", type=int, default=1, help="Must be 1 for Soft Token Meta-LoRA")
    
    # Test-Time Adaptation
    parser.add_argument("--do_tta", action="store_true", help="Enable Test-Time Adaptation")
    parser.add_argument("--tta_steps", type=int, default=5, help="Number of gradient steps for TTA")
    parser.add_argument("--tta_lr", type=float, default=5e-5, help="Learning rate for TTA")
    
    return parser.parse_args()

def get_device():
    if torch.cuda.is_available():
        return "cuda"
    try:
        import torch_npu
        if torch.npu.is_available():
            return "npu"
    except:
        pass
    return "cpu"

def load_prefs(args, domains):
    """Load Global and Transferred Preferences into memory."""
    g_prefs = {}
    t_prefs = {d: {} for d in domains}
    
    # Load Global
    if args.use_global_pref and args.global_pref_path and os.path.exists(args.global_pref_path):
        print(f"[Data] Loading Global Preferences from {args.global_pref_path}")
        with open(args.global_pref_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    uid = str(obj.get('user_id'))
                    
                    # [Updated] Match LLMTaskLoader Logic
                    if 'GP_CORE' in obj and 'GP_FLEX' in obj:
                        core = obj['GP_CORE'].replace('\n', ' ').strip()
                        flex = obj['GP_FLEX'].replace('\n', ' ').strip()
                        text = f"Core Values: {core} Flexibility: {flex}"
                    else:
                        text = obj.get('generated_preference', obj.get('preference', '')).strip()
                    
                    if text:
                        g_prefs[uid] = text
                except: pass
    
    # Load Transferred
    if args.use_transferred_pref and args.transferred_pref_dir:
        print(f"[Data] Loading Transferred Preferences from {args.transferred_pref_dir}")
        for d in domains:
            try:
                # Assuming filename pattern matching LLMTaskLoader
                fpath = os.path.join(args.transferred_pref_dir, f"{d}_transferred_preferences.jsonl")
                if os.path.exists(fpath):
                    with open(fpath, 'r', encoding='utf-8') as f:
                        for line in f:
                            try:
                                obj = json.loads(line)
                                uid = str(obj.get('user_id'))
                                content = obj.get('inferred_preferences', '').strip()
                                if content:
                                    t_prefs[d][uid] = content # [Updated] Raw content only
                            except: pass
            except: pass
                
    return g_prefs, t_prefs

def construct_structured_prompt(domain, global_pref, transferred_pref, history, current_question, n_shots=0):
    """
    Constructs a sophisticated system prompt using Llama 3 special tokens and 
    Modular Structured Prompting technique efficiently.
    Args:
        global_pref: String containing global user profile
        transferred_pref: String containing collaborative knowledge
    """
    parts = []
    
    # 1. Base Header
    parts.append("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n")
    
    # 2. Role Definition
    parts.append(f"# Role & Context\nYou are a personalized AI assistant specialized in the \"{domain}\" domain. Use the user's profile and domain knowledge to answer.")

    # 3. Global Preference (User's General Profile)
    if global_pref:
        parts.append(f"\n# User Profile (Global)\nThe user has the following core values and behavioral preferences:\n{global_pref}")

    # 4. Transferred Preference (Community Knowledge)
    if transferred_pref:
        parts.append(f"\n# Community Context (Collaborative Transfer)\nSimilar users in this domain ({domain}) tend to be interested in:\n{transferred_pref}")

    # 5. Domain Knowledge Injection Note
    parts.append(f"\n# Domain Knowledge Injection\n(Internal Note: Domain-specific Soft-Tokens have been injected into your embedding space to provide expert knowledge about {domain}.)")

    parts.append("<|eot_id|>")
    
    # 6. History Injection
    # Limit history to n_shots
    context_turns = []
    if n_shots > 0 and history:
        # Take last n_shots turns
        context_turns = history[-n_shots:] if len(history) > n_shots else history
        
    for turn in context_turns:
        role = "user" if turn.get('speaker') == "human" else turn.get('speaker', 'assistant')
        content = turn.get('text', '')
        parts.append(f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>")

    # 7. Current Question
    parts.append(f"<|start_header_id|>user<|end_header_id|>\n\n{current_question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
    
    return "".join(parts)

def perform_tta_with_soft_token(model, tokenizer, history, system_extra, soft_token, steps, lr, device):
    """
    TTA with Soft Token Injection.
    """
    if not history: return None
    
    # 1. Capture original LoRA weights (CPU)
    org_state = {k: v.cpu().clone() for k, v in model.named_parameters() if "lora" in k and v.requires_grad}
    
    # 2. Construct Training Text
    messages = []
    base_sys = "You are a personalized AI assistant. Answer the user query based on their history and preferences."
    if system_extra:
        base_sys += f" {system_extra}"
    messages.append({"role": "system", "content": base_sys})
    
    for turn in history:
        if 'speaker' not in turn: continue
        role = "user" if turn['speaker'] == "human" else turn['speaker']
        messages.append({"role": role, "content": turn['text']})
        
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(device)
    input_ids = inputs.input_ids
    
    # 3. Create Inputs Embeds with Soft Token
    # soft_token: [1, 1, 4096]
    input_embeds_base = model.get_input_embeddings()(input_ids)
    
    if soft_token is not None:
        inputs_embeds = torch.cat([soft_token, input_embeds_base], dim=1)
        # Fix Labels: Prepend -100 so we don't calculate loss on soft token
        labels_base = input_ids.clone()
        prefix_labels = torch.full((1, soft_token.size(1)), -100, dtype=torch.long, device=device)
        labels = torch.cat([prefix_labels, labels_base], dim=1)
    else:
        inputs_embeds = input_embeds_base
        labels = input_ids.clone()

    # 4. Train
    model.train()
    optimizer = torch.optim.SGD([p for n,p in model.named_parameters() if "lora" in n], lr=lr)
    
    for _ in range(steps):
        optimizer.zero_grad()
        outputs = model(inputs_embeds=inputs_embeds, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        
    model.eval()
    return org_state

def restore_tta_model(model, org_state):
    if org_state is None: return
    with torch.no_grad():
        for k, v in model.named_parameters():
            if k in org_state:
                v.copy_(org_state[k].to(v.device))

def main():
    args = parse_args()
    logger = setup_logger(args.log_file)
    device = get_device()
    args.batch_size = 1 # Force batch size 1 for Soft Token logic simplicity
    
    logger.info(f"=== Starting Meta-LoRA Evaluation ===")
    logger.info(f"Model: {args.base_model_path}")
    logger.info(f"LoRA: {args.lora_path}")
    logger.info(f"Global Pref: {args.use_global_pref}")

    # 1. Load Tokenizer & Model
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_path)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    
    dtype = torch.float16
    attn_impl = "sdpa"
    if device == "cuda" and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model_path,
        torch_dtype=dtype,
        device_map=device,
        trust_remote_code=True,
        attn_implementation=attn_impl
    )
    
    if args.lora_path and args.lora_path.lower() != "none":
        # Robust LoRA Loading: Handle custom keys (like 'alora_invocation_tokens') 
        # that might exist in adapter_config.json but are not supported by the current PEFT version.
        adapter_config_path = os.path.join(args.lora_path, "adapter_config.json")
        peft_config = None
        
        if os.path.exists(adapter_config_path):
            try:
                with open(adapter_config_path, 'r', encoding='utf-8') as f:
                    config_dict = json.load(f)
                
                # Dynamic Key Filtering
                import inspect
                # Get valid arguments for LoraConfig
                sig = inspect.signature(LoraConfig.__init__)
                valid_keys = set(sig.parameters.keys())
                valid_keys.discard('self')
                valid_keys.discard('kwargs') # kwargs might accept things, but safer to be explicit
                
                # Identify unknown keys
                unknown_keys = [k for k in config_dict.keys() if k not in valid_keys and k != 'peft_type']
                
                if unknown_keys:
                    logger.warning(f"Sanitizing adapter_config.json. Removing unsupported keys: {unknown_keys}")
                    for k in unknown_keys:
                        del config_dict[k]
                
                # Create Config Object
                if config_dict.get('peft_type') == 'LORA':
                    peft_config = LoraConfig(**config_dict)
                    
            except Exception as e:
                logger.warning(f"Failed to sanitize adapter_config: {e}. Attempting standard load.")

        if peft_config:
            logger.info("Loading LoRA with sanitized config...")
            model = PeftModel.from_pretrained(model, args.lora_path, config=peft_config)
        else:
            logger.info("Loading LoRA with standard config...")
            model = PeftModel.from_pretrained(model, args.lora_path)
        
    if args.do_tta:
        for name, param in model.named_parameters():
             if "lora" in name: param.requires_grad = True
             else: param.requires_grad = False
    else:
        model.eval()

    # 2. Init SoftTokenManager
    token_manager = None
    if SoftTokenManager:
        class MockConfig:
            """Mimics meta-lora/Config.py for SoftTokenManager compatibility"""
            def __init__(self):
                # === Required by SoftTokenManager ===
                self.domain_emb_path = args.domain_emb_path
                self.device = device
                
                # Domain Attention Config (from Config.py)
                self.use_domain_attention = True 
                self.domain_top_k = 6         # [Updated] Match Config
                self.domain_threshold = 0.55  # [Updated] Match Config
                self.use_domain_soft_token = True
                
                # [FIX] Match Dimensions with Checkpoint 
                self.domain_hidden_size = 256 
                self.domain_feature_dim = 256
                self.domain_output_dim = 256
                self.domain_dropout = 0.1
                self.num_domains = 20
                self.domain_num_heads = 4
                
                # Adapter Path Logic
                if args.projector_path and os.path.exists(os.path.join(args.projector_path, "multidomain_adapter.bin")):
                     self.adapter_model_path = args.projector_path
                elif args.lora_path and os.path.exists(os.path.join(args.lora_path, "multidomain_adapter.bin")):
                     self.adapter_model_path = args.lora_path
                else:
                     self.adapter_model_path = args.projector_path
                     if not os.path.exists(os.path.join(self.adapter_model_path, "multidomain_adapter.bin")):
                         pass # logger not available in scope easily or just pass, Config init shouldn't log ideally or use print
                         print(f"[Warning] multidomain_adapter.bin not found in {self.adapter_model_path}")

        try:
            logger.info(f"Initializing SoftTokenManager...")
            logger.info(f" - Emb Path: {args.domain_emb_path}")
            # Mock the Config object
            cfg = MockConfig()
            logger.info(f" - Adapter Path: {cfg.adapter_model_path}")
            
            token_manager = SoftTokenManager(cfg, llama_embed_dim=model.config.hidden_size)
            logger.info("[Success] SoftTokenManager Initialized.")
        except Exception as e:
            logger.error(f"SoftTokenManager Init Failed: {e}")
            return

    # 3. Load Prefs & Data
    g_prefs, t_prefs = load_prefs(args, args.domains)
    all_tasks = []
    
    for domain in args.domains:
        file_path = os.path.join(args.data_dir, f"{domain}.jsonl")
        if not os.path.exists(file_path): continue
        
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    user_data = json.loads(line)
                    user_id = str(user_data.get('user_id'))
                    qas = user_data.get('qa', [])
                    if not qas: continue
                    
                    sys_extra = ""
                    if user_id in g_prefs: sys_extra += f" {g_prefs[user_id]}"
                    if domain in t_prefs and user_id in t_prefs[domain]: sys_extra += f" {t_prefs[domain][user_id]}"
                    
                    history = user_data.get('dialogues', [])[0].get('conversation', []) if user_data.get('dialogues') else []
                    if args.few_shot > 0: history = history[-args.few_shot*2:]
                    
                    for qa in qas:
                        all_tasks.append({
                            "user_id": user_id,
                            "domain": domain,
                            "question": qa['question'],
                            "truth": qa['personalized_answer'],
                            "history": history,
                            "system_extra": sys_extra
                        })
                except: pass
                
    logger.info(f"Loaded {len(all_tasks)} tasks.")
    
    # 4. Loop
    results = []
    for task in tqdm(all_tasks, desc="Evaluating"):
        # A. Get Soft Token
        soft_token = None
        if token_manager:
            soft_token = token_manager.get_domain_soft_token(task['domain']) # [1, 1, 4096]
            # [FIX] Cast Soft Token to model dtype (bfloat16/float16) to prevent mismatch error
            if soft_token is not None:
                soft_token = soft_token.to(dtype=model.dtype)
        
        # B. TTA
        restore = None
        if args.do_tta:
            restore = perform_tta_with_soft_token(
                model, tokenizer, task['history'], 
                task['system_extra'], soft_token, 
                args.tta_steps, args.tta_lr, device
            )
            
        # C. Inference
        # Retrieve prefs
        uid = str(task['user_id'])
        d_name = task['domain']
        g_pref = g_prefs.get(uid, "")
        t_pref = t_prefs.get(d_name, {}).get(uid, "")
        
        prompt = construct_structured_prompt(d_name, g_pref, t_pref, task['history'], task['question'], n_shots=args.few_shot)
        
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096).to(device)
        input_ids = inputs.input_ids
        attention_mask = inputs.attention_mask
        
        # Inject Soft Token
        input_embeds_base = model.get_input_embeddings()(input_ids)
        if soft_token is not None:
             # Ensure dtype match
             if soft_token.dtype != input_embeds_base.dtype:
                 soft_token = soft_token.to(input_embeds_base.dtype)
                 
             final_embeds = torch.cat([soft_token, input_embeds_base], dim=1)
             # Fix Attention Mask: [1] + [L]
             ones = torch.ones((1, 1), dtype=attention_mask.dtype, device=device)
             final_mask = torch.cat([ones, attention_mask], dim=1)
        else:
             final_embeds = input_embeds_base
             final_mask = attention_mask
             
        with torch.no_grad():
            outputs = model.generate(
                inputs_embeds=final_embeds,
                attention_mask=final_mask,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id # Explicit EOS
            )
            
        gen_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        results.append({
            "user_id": task['user_id'],
            "domain": task['domain'],
            "question": task['question'],
            "prediction": gen_text.strip(),
            "truth": task['truth']
        })
        
        if restore: restore_tta_model(model, restore)
        
    with open(args.output_file, 'w', encoding='utf-8') as f:
        for r in results: f.write(json.dumps(r, ensure_ascii=False)+"\n")

if __name__ == "__main__":
    main()
