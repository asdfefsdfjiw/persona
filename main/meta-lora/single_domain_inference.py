#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""

Example:
python fewshot_inference.py \
  --domain Major \
  --few_shot \
  --few_shot_k 10 \
  --inner_steps 3 \
  --batch_size 64 \
  --max_input_tokens 2048 \
  --max_new_tokens 128 \
  --output_file ALL_nopac_10/Major.jsonl \
  --display_limit 5 \
"""

from __future__ import annotations

import os
import sys
import json
import random
import argparse
import inspect
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel, LoraConfig
try:
    from torch.cuda.amp import autocast, GradScaler
    has_amp = True
except ImportError:
    has_amp = False

# Ensure we can import from local modules
current_dir = os.path.dirname(os.path.abspath(__file__))
meta_lora_dir = os.path.join(os.path.dirname(current_dir), "meta-lora")
for path in [current_dir, meta_lora_dir]:
    if path not in sys.path:
        sys.path.append(path)

from Config import Config
from SoftTokenManager import SoftTokenManager



def construct_structured_prompt(domain: str,
                                user_profile: str,
                                transferred_pref: str,
                                history: List[Dict[str, Any]],
                                question: str,
                                soft_tok: str) -> str:

    parts: List[str] = []


    parts.append("<|begin_of_text|>")
    parts.append(soft_tok)
    parts.append("<|start_header_id|>system<|end_header_id|>\n\n")


    parts.append(f"# Role & Context\nYou are a personalized AI assistant specialized in the \"{domain}\" domain. Use the user's profile and domain knowledge to answer.")

    if user_profile:
        parts.append(f"\n# User Profile (Global)\nThe user has the following core values and behavioral preferences:\n{user_profile.strip()}")


    if transferred_pref:
        parts.append(f"\n# Community Context (Collaborative Transfer)\nSimilar users in this domain ({domain}) tend to be interested in:\n{transferred_pref.strip()}")
    

    parts.append(f"\n# Domain Knowledge Injection\n(Internal Note: Domain-specific Soft-Tokens have been injected into your embedding space to provide expert knowledge about {domain}.)")

    parts.append("<|eot_id|>")

    for turn in history[-3:]:
        role = "user" if turn.get("speaker") in ("human", "user") else "assistant"
        content = (turn.get("text") or "").strip()
        if not content:
            continue
        parts.append(f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>")

    parts.append(f"<|start_header_id|>user<|end_header_id|>\n\n{question.strip()}<|eot_id|>"
                 f"<|start_header_id|>assistant<|end_header_id|>\n\n")

    return "".join(parts)



def load_tasks_for_domain(data_dir: str,
                          domain: str,
                          global_pref_path: str,
                          transferred_pref_dir: str) -> List[Dict[str, Any]]:
    file_path = os.path.join(data_dir, f"{domain}.jsonl")
    print(f"[Data] Accessing: {file_path}")


    g_prefs: Dict[str, str] = {}
    if os.path.exists(global_pref_path):
        try:
            with open(global_pref_path, "r", encoding="utf-8") as f:
                for line in f:
                    p = json.loads(line)
                    uid = str(p.get("user_id"))
                    if "GP_CORE" in p and "GP_FLEX" in p:
                        text = f"Core: {p['GP_CORE'].strip()} Flex: {p['GP_FLEX'].strip()}"
                    else:
                        text = p.get("generated_preference", p.get("preference", "")).strip()
                    if text:
                        g_prefs[uid] = text
        except Exception as e:
            print(f"Warning loading global prefs: {e}")

    t_prefs: Dict[str, str] = {}
    if os.path.exists(transferred_pref_dir):
        t_file = os.path.join(transferred_pref_dir, f"{domain}_transferred_preferences.jsonl")
        if os.path.exists(t_file):
            try:
                with open(t_file, "r", encoding="utf-8") as f:
                    for line in f:
                        p = json.loads(line)
                        uid = str(p.get("user_id"))
                        text = (p.get("inferred_preferences") or "").strip()
                        if text:
                            t_prefs[uid] = text
            except Exception as e:
                print(f"Warning loading transferred prefs: {e}")

    tasks: List[Dict[str, Any]] = []
    if not os.path.exists(file_path):
        print(f"Error: Data file {file_path} not found.")
        return tasks

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                u = json.loads(line)
                uid = str(u.get("user_id"))
                if not (u.get("qa") and u.get("dialogues")):
                    continue

                qa = u["qa"][0]  # 1 QA per user
                history = u["dialogues"][0]["conversation"]

                tasks.append({
                    "user_id": uid,
                    "domain": domain,
                    "question": qa["question"],
                    "truth": qa.get("personalized_answer", ""),
                    "history": history,
                    "global_pref": g_prefs.get(uid, ""),
                    "transferred_pref": t_prefs.get(uid, ""),
                    "user_data": u  # Store full user data for Few-Shot adaptation
                })
            except Exception:
                pass

    return tasks

def load_lora_adapter(base_model, adapter_path: str):
    config_file = os.path.join(adapter_path, "adapter_config.json")
    if not os.path.exists(config_file):
        return PeftModel.from_pretrained(base_model, adapter_path)

    with open(config_file, "r", encoding="utf-8") as f:
        raw = json.load(f)

    # Filter keys to those LoraConfig accepts (prevents "unexpected keyword" errors)
    sig = inspect.signature(LoraConfig.__init__)
    allowed = set(sig.parameters.keys())
    allowed.discard("self")

    clean = {k: v for k, v in raw.items() if k in allowed}
    peft_config = LoraConfig(**clean)
    model = PeftModel.from_pretrained(base_model, adapter_path, config=peft_config)
    return model


def install_soft_token_as_special_token(model, tokenizer, soft_token: torch.Tensor, token_str: str) -> int:
    """
    soft_token: [1, 1, D] (or [D]) -> install into tokenizer/model as a special token embedding.
    Returns token_id.
    """
    if token_str not in tokenizer.get_vocab():
        tokenizer.add_special_tokens({"additional_special_tokens": [token_str]})
        model.resize_token_embeddings(len(tokenizer))

    token_id = tokenizer.convert_tokens_to_ids(token_str)
    emb = model.get_input_embeddings().weight  # [V, D]

    st = soft_token
    if st.dim() == 3:
        st = st[0, 0, :]
    elif st.dim() == 2:
        st = st[0, :]
    st = st.to(dtype=emb.dtype, device=emb.device)

    with torch.no_grad():
        emb[token_id].copy_(st)

    return token_id

def generate_batch(model, tokenizer, prompts: List[str], device: torch.device,
                   max_input_tokens: int, max_new_tokens: int,
                   do_sample: bool, temperature: float, top_p: float) -> List[str]:
    batch = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_input_tokens,
    )
    batch = {k: v.to(device) for k, v in batch.items()}

    with torch.inference_mode():
        out = model.generate(
            **batch,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=top_p if do_sample else None,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Decode only newly generated tokens per sample (handle variable input lengths)
    attn = batch["attention_mask"]  # [B, L]
    in_lens = attn.sum(dim=1).tolist()
    texts: List[str] = []
    for i in range(out.size(0)):
        gen_ids = out[i, int(in_lens[i]):]
        texts.append(tokenizer.decode(gen_ids, skip_special_tokens=True))
    return texts


def bucket_indices_by_length(lengths: List[int], bucket_size: int) -> List[List[int]]:
    """
    Sort by prompt length; then group into batches to minimize padding.
    """
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    buckets: List[List[int]] = []
    for i in range(0, len(order), bucket_size):
        buckets.append(order[i:i + bucket_size])
    return buckets


def inner_loop_adapt(model, tokenizer, support_dialogues: List[str], 
                    inner_steps: int, inner_lr: float, device: torch.device, 
                    use_amp: bool = True) -> Dict[str, torch.Tensor]:
    
    model.train()  # Enable dropout for adaptation
    
    lora_params = []
    for n, p in model.named_parameters():
        if "lora" in n.lower():
            p.requires_grad = True
            lora_params.append(p)
    
    if len(lora_params) == 0:
        print(f"Warning: No LoRA parameters found!")
        return {}
    

    original_params = {n: p.clone().detach() for n, p in model.named_parameters() if "lora" in n.lower()}
    
    # Prepare optimizer for inner loop
    optimizer = torch.optim.SGD(lora_params, lr=inner_lr)
    
    scaler = GradScaler() if use_amp and has_amp and device.type != "cpu" else None
    
    # Inner loop adaptation

    for step in range(inner_steps):
        total_loss = 0.0

        batch_size = 2 
        num_batches = (len(support_dialogues) + batch_size - 1) // batch_size
        
        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(support_dialogues))

            batch_dialogues = support_dialogues[start_idx:end_idx]
            batch_tokens = tokenizer(
                batch_dialogues,
                return_tensors="pt",
                truncation=True,
                max_length=512, 
                padding=True    
            ).to(device)

            if scaler is not None:
                with autocast():
                    outputs = model(**batch_tokens, labels=batch_tokens["input_ids"])
                    loss = outputs.loss
            else:
                outputs = model(**batch_tokens, labels=batch_tokens["input_ids"])
                loss = outputs.loss
            
            total_loss += loss.item() * (end_idx - start_idx)
            
            # Backward pass
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
        
        # Update parameters
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad()
        
        # Only print first and last step
        if step == 0 or step == inner_steps - 1:
            avg_loss = total_loss / len(support_dialogues)
            print(f"  Step {step+1}/{inner_steps}, Loss: {avg_loss:.4f}")
    
    # Get adapted parameters
    adapted_params = {n: p.clone().detach() for n, p in model.named_parameters() if "lora" in n.lower()}
    
    # Restore original parameters (for next user)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora" in n.lower() and n in original_params:
                p.copy_(original_params[n])
                p.requires_grad = False  
    
    model.eval()
    return adapted_params


def apply_adapted_params(model, adapted_params: Dict[str, torch.Tensor]):
    """Temporarily apply adapted parameters to model."""
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora" in n.lower() and n in adapted_params:
                p.copy_(adapted_params[n])


def extract_support_dialogues(user_data: Dict[str, Any], k_shot: int, 
                             sys_prompt: str, tokenizer) -> List[str]:
    """
    Extract k_shot dialogue turns from user's history as Support Set.
    Returns list of formatted dialogue strings (input+target).
    """
    dialogue = user_data.get('dialogues', [[]])[0].get('conversation', [])
    
    # Find assistant responses
    assist_indices = [i for i, turn in enumerate(dialogue) if turn.get('speaker') == 'assistant']
    
    if len(assist_indices) < k_shot:
        selected_indices = assist_indices  # Use all available
    else:
        # Randomly sample k_shot turns
        selected_indices = random.sample(assist_indices, k_shot)
        selected_indices.sort()  # Keep chronological order
    
    support_samples = []
    for idx in selected_indices:
        # Build context (system + history up to this point)
        context_parts = [sys_prompt]
        
        # Add dialogue history before this assistant response
        for i in range(idx):
            role = "user" if dialogue[i].get('speaker') in ('human', 'user') else "assistant"
            text = dialogue[i].get('text', '').strip()
            if text:
                context_parts.append(f"<|start_header_id|>{role}<|end_header_id|>\n\n{text}<|eot_id|>")
        
        # Target: assistant's reply at this index
        assistant_reply = dialogue[idx].get('text', '').strip()
        if assistant_reply:
            context_parts.append(f"<|start_header_id|>assistant<|end_header_id|>\n\n{assistant_reply}<|eot_id|>")
        
        full_text = "".join(context_parts)
        if full_text.strip():  # Only add non-empty dialogues
            support_samples.append(full_text)
    
    return support_samples

def main():
    parser = argparse.ArgumentParser(description="Fast Meta-LoRA Single-Domain Inference (Ascend-friendly)")
    parser.add_argument("--domain", type=str, default="Major", help="Target domain (case-sensitive to your file)")
    parser.add_argument("--limit", type=int, default=-1, help="Max users to process (-1 for all)")
    parser.add_argument("--display_limit", type=int, default=5, help="Print first N results")
    parser.add_argument("--output_file", type=str, default="inference_results.jsonl", help="Output JSONL path")

    # Speed knobs
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for generation (try 8/16/24 on 64GB)")
    parser.add_argument("--max_input_tokens", type=int, default=2048, help="Truncate prompt to this length")
    parser.add_argument("--max_new_tokens", type=int, default=128, help="Max generated tokens")
    parser.add_argument("--greedy", action="store_true", help="Greedy decode (faster, deterministic)")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.9)

    # Optional NPU compile
    parser.add_argument("--npu_compile", action="store_true", help="Enable torch.npu JIT compile mode (offline runs)")
    
    # Few-Shot Adaptation parameters
    parser.add_argument("--few_shot", action="store_true", help="Enable Few-Shot adaptation (use user's dialogue history)")
    parser.add_argument("--few_shot_k", type=int, default=5, help="Number of dialogue turns for adaptation (1-10)")
    parser.add_argument("--inner_steps", type=int, default=2, help="Number of gradient steps (epochs) for adaptation. Each step trains on all k dialogues.")
    parser.add_argument("--inner_lr", type=float, default=5e-5, help="Learning rate for inner loop adaptation")
    parser.add_argument("--few_shot_include_history", action="store_true", help="Include dialogue history in generation prompt (default: False for pure Meta-Learning)")

    args = parser.parse_args()
    
    # Validate few_shot_k
    if args.few_shot and not (1 <= args.few_shot_k <= 10):
        print("Warning: few_shot_k should be between 1-10, setting to 5")
        args.few_shot_k = 5

    print(f"=== [Inference] Domain: {args.domain} ===")
    if args.few_shot:
        history_mode = "with history in prompt" if args.few_shot_include_history else "pure Meta-Learning (no history in prompt)"
        print(f"[Mode] Few-Shot Adaptation (k={args.few_shot_k}, inner_steps={args.inner_steps}, inner_lr={args.inner_lr})")
        print(f"       Support Set: {args.few_shot_k} dialogues, trained for {args.inner_steps} epochs")
        print(f"       Generation: {history_mode}")
    else:
        print(f"[Mode] Zero-Shot Inference (No adaptation)")


    cfg = Config()

    # Find adapter checkpoint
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
        return

    device = None
    if hasattr(torch, "npu") and torch.npu.is_available():
        device = torch.device("npu:0")
        if args.npu_compile:
            try:
                import torch_npu  # noqa
                torch.npu.set_compile_mode(jit_compile=True)
                print("[NPU] jit_compile enabled.")
            except Exception as e:
                print(f"[NPU] Failed to enable compile mode: {e}")
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    print(f"Base Model: {cfg.base_model_path}")
    print(f"Adapter:    {adapter_path}")
    print(f"Device:     {device}")


    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # better for decoder-only generation

    dtype = torch.bfloat16
    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            cfg.base_model_path,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
    except Exception:
        dtype = torch.float16
        base_model = AutoModelForCausalLM.from_pretrained(
            cfg.base_model_path,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )

    base_model.to(device)

    try:
        model = load_lora_adapter(base_model, adapter_path)
        print("✓ LoRA Adapter loaded.")
    except Exception as e:
        print(f"Failed to load LoRA: {e}")
        return

    model.to(device)
    model.eval()

    cfg.domain_hidden_size = 256
    cfg.domain_feature_dim = 256
    token_manager = SoftTokenManager(cfg, llama_embed_dim=model.base_model.config.hidden_size)

    print(f"\n[Fusion] Generating Soft-Token for '{args.domain}'...")
    soft_token, info = token_manager.get_domain_soft_token(args.domain, return_info=True)

    SOFT_TOK_STR = "<|domain_soft|>"
    if soft_token is not None:
        soft_token = soft_token.to(dtype=dtype, device=device)
        _ = install_soft_token_as_special_token(model, tokenizer, soft_token, SOFT_TOK_STR)
        print("✓ Soft-Token installed as special token embedding.")

        neighbors = info.get("neighbors", []) if isinstance(info, dict) else []
        print("   Neighbors:")
        if neighbors:
            for n in neighbors:
                val = n.get("similarity", n.get("score", 0.0))
                print(f"    - {n.get('name','?')}: {val:.4f}")
        else:
            print("    - None")
    else:
        # Still add token (embedding will be random); you can also choose to skip it
        if SOFT_TOK_STR not in tokenizer.get_vocab():
            tokenizer.add_special_tokens({"additional_special_tokens": [SOFT_TOK_STR]})
            model.resize_token_embeddings(len(tokenizer))
        print("⚠ Soft-Token generation failed; proceeding with token placeholder.")

    tasks = load_tasks_for_domain(cfg.data_dir, args.domain, cfg.global_pref_path, cfg.transferred_pref_path)
    if args.limit > 0:
        tasks = tasks[:args.limit]
    print(f"Loaded {len(tasks)} users.")

    if len(tasks) == 0:
        print("No tasks found. Check domain name and data paths.")
        return


    prompts: List[str] = []
    lengths: List[int] = []
    results: List[Dict[str, Any]] = []

    print("\n[Prep] Building prompts & measuring lengths...")
    for t in tqdm(tasks, desc="Prompts"):
        history_for_prompt = t.get("history", []) if (not args.few_shot or args.few_shot_include_history) else []
        
        p = construct_structured_prompt(
            args.domain,
            t.get("global_pref", ""),
            t.get("transferred_pref", ""),
            history_for_prompt,
            t.get("question", ""),
            SOFT_TOK_STR,
        )
        prompts.append(p)
        # length estimate without special tokens (fast enough; helps bucketing)
        lengths.append(len(tokenizer(p, add_special_tokens=False)["input_ids"]))

        results.append({
            "user_id": int(t["user_id"]) if str(t["user_id"]).isdigit() else t["user_id"],
            "domain": args.domain,
            "question": t["question"],
            "model_response": "",  # fill later
            "personalized_answer": t.get("truth", "")
        })

    do_sample = not args.greedy
    
    if args.few_shot:
        # Few-Shot Mode: Per-user adaptation
        print("\n[Run] Starting Few-Shot inference (per-user adaptation)...")
        print("OPTIMIZATIONS: Mixed precision + Batch tokenization + Gradient accumulation")

        sys_prompts = []
        for t in tasks:
            sys_prompt = construct_structured_prompt(
                args.domain, 
                t.get("global_pref", ""),
                t.get("transferred_pref", ""),
                [],  # No history
                "",  # No question
                SOFT_TOK_STR
            ).split("<|start_header_id|>user<|end_header_id|>")[0]
            sys_prompts.append(sys_prompt)
        
        # Process each user
        for i, t in enumerate(tqdm(tasks, desc="Users", ncols=100)):
            # Step 1: Extract Support Set
            support_dialogues = extract_support_dialogues(
                t["user_data"], 
                args.few_shot_k, 
                sys_prompts[i],  # Use pre-computed
                tokenizer
            )
            
            if len(support_dialogues) == 0:
                # Fall back to zero-shot (silent)
                batch_answers = generate_batch(
                    model=model,
                    tokenizer=tokenizer,
                    prompts=[prompts[i]],
                    device=device,
                    max_input_tokens=args.max_input_tokens,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=do_sample,
                    temperature=args.temperature,
                    top_p=args.top_p,
                )
                results[i]["model_response"] = batch_answers[0]
                continue
            if i == 0 or (i+1) % 50 == 0:
                print(f"\n[User {i+1}/{len(tasks)}] k={len(support_dialogues)} dialogues")
            
            # Step 2: Inner Loop Adaptation (optimized)
            adapted_params = inner_loop_adapt(
                model=model,
                tokenizer=tokenizer,
                support_dialogues=support_dialogues,
                inner_steps=args.inner_steps,
                inner_lr=args.inner_lr,
                device=device,
                use_amp=True  # Enable mixed precision
            )
            
            if not adapted_params:  # Empty dict
                results[i]["model_response"] = "[ERROR: No LoRA params]"
                continue
            
            # Step 3: Apply adapted parameters
            apply_adapted_params(model, adapted_params)
            
            # Step 4: Generate with adapted model
            batch_answers = generate_batch(
                model=model,
                tokenizer=tokenizer,
                prompts=[prompts[i]],
                device=device,
                max_input_tokens=args.max_input_tokens,
                max_new_tokens=args.max_new_tokens,
                do_sample=do_sample,
                temperature=args.temperature,
                top_p=args.top_p,
            )
            
            results[i]["model_response"] = batch_answers[0]
            
            # Note: Original params already restored in inner_loop_adapt()
            
    else:
        # Zero-Shot Mode: Batched inference (faster)
        print("\n[Run] Starting Zero-Shot batched inference...")
        buckets = bucket_indices_by_length(lengths, args.batch_size)
        
        for b, idxs in enumerate(tqdm(buckets, desc="Batches")):
            batch_prompts = [prompts[i] for i in idxs]
            batch_answers = generate_batch(
                model=model,
                tokenizer=tokenizer,
                prompts=batch_prompts,
                device=device,
                max_input_tokens=args.max_input_tokens,
                max_new_tokens=args.max_new_tokens,
                do_sample=do_sample,
                temperature=args.temperature,
                top_p=args.top_p,
            )

            for i, ans in zip(idxs, batch_answers):
                results[i]["model_response"] = ans


    print("\n[Preview]")
    for i in range(min(args.display_limit, len(tasks))):
        print(f"\n--- Result {i+1} (User {results[i]['user_id']}) ---")
        print(f"Q: {results[i]['question']}")
        print(f"A(Model): {results[i]['model_response']}")
        print(f"A(Truth): {results[i]['personalized_answer']}")

    out_path = Path(args.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)  # fix FileNotFoundError
    print(f"\nSaving {len(results)} results to {out_path} ...")
    with out_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("Done.")


if __name__ == "__main__":
    main()
