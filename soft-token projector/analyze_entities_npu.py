import os
import json
import glob
import argparse
import torch
import random
import time
from tqdm import tqdm
from typing import List, Dict
from transformers import AutoTokenizer, AutoModelForCausalLM

try:
    import torch_npu
    from torch_npu.contrib import transfer_to_npu
    print("★ Detected Huawei Ascend NPU - Enabled torch_npu")
    DEVICE = torch.device("npu:0")
    
    torch.npu.set_compile_mode(jit_compile=False) 
    print("★ NPU Optimization: jit_compile=False (Dynamic Shape Support)")
except ImportError:
    if torch.cuda.is_available():
        DEVICE = torch.device("cuda:0")
        print("★ Using CUDA GPU")
    else:
        DEVICE = torch.device("cpu")
        print("★ Using CPU")


EXCLUDED_DOMAINS = {"Politics", "Music", "Finance", "Beauty", "Food"}

ENTITY_TYPES = [
    "activity", "product", "concept", "field_of_study", "creative_work", 
    "person", "lifestyle", "media_content", "skill", "organization", 
    "location", "event", "technology", "social_issue", "other"
]

PROMPT_TEMPLATE = """
Identify all entities in the text below and classify them into one of these categories:
{types_formatted}

Text: "{text}"

Output a JSON object with a single key "entities", which is a list of objects with "name" and "type".
Example: {{"entities": [{{"name": "iPhone", "type": "product"}}, {{"name": "running", "type": "activity"}}]}}
If no entities are found, return {{"entities": []}}.
JSON Output:
"""

def parse_llm_output(output_text):
    """Robust JSON parsing from LLM output, returns (entities, is_json_success)"""
    try:
        # Find the first '{' and last '}'
        start_idx = output_text.find('{')
        end_idx = output_text.rfind('}')
        
        if start_idx != -1 and end_idx != -1:
            json_str = output_text[start_idx : end_idx + 1]
            data = json.loads(json_str)
            if "entities" in data and isinstance(data["entities"], list):
                return data["entities"], True
    except Exception as e:
        pass
    return [], False

def get_all_text_from_line(data_item, max_turns=None):
    """
    Extract relevant text from a single data line (conversations + qa).
    Optimized: Only user turns in conversation, question + personalized_answer in QA.
    """
    texts = []

    if "dialogues" in data_item:
        for dialogue in data_item["dialogues"]:
            if "conversation" in dialogue:
                convs = dialogue["conversation"]
                # Filter for user turns
                user_turns = [t["text"] for t in convs if t.get("speaker") == "user" and t.get("text", "").strip()]
                
                # Random Sampling if max_turns is set
                if max_turns is not None and max_turns > 0 and len(user_turns) > max_turns:
                    user_turns = random.sample(user_turns, max_turns)
                
                texts.extend(user_turns)
    
    if "qa" in data_item:
        for qa_item in data_item["qa"]:
            if "question" in qa_item:
                texts.append(qa_item["question"])
            if "personalized_answer" in qa_item:
                texts.append(qa_item["personalized_answer"])
            # Removed general_answer to reduce volume
                
    return texts

def process_domain(model, tokenizer, file_path, output_dir, batch_size=4, max_turns=None):
    domain_name = os.path.basename(file_path).replace("_data.jsonl", "").replace(".jsonl", "")
    
    if domain_name in EXCLUDED_DOMAINS:
        print(f"Skipping excluded domain: {domain_name}")
        return

    print(f"Processing domain: {domain_name}")
    
    # Metrics
    entity_counts = {t: 0 for t in ENTITY_TYPES}
    total_entities = 0
    total_texts_analyzed = 0
    total_tokens_approx = 0
    json_fail_count = 0
    empty_entities_count = 0
    
    # Format types for prompt
    types_formatted = "\n".join([f"- {t}" for t in ENTITY_TYPES])
    
    # Streaming Batch Processing
    batch_texts = []
    
    # Count total lines for progress bar (fast scan)
    total_lines = 0
    with open(file_path, 'r', encoding='utf-8') as f:
        for _ in f: total_lines += 1
        
    pbar = tqdm(total=total_lines, desc=f"Analyzing {domain_name}", unit="line")
    start_time = time.time()
    
    def process_batch(texts):
        nonlocal total_entities, json_fail_count, empty_entities_count
        if not texts: return
        
        # Construct prompts
        prompts = []
        for text in texts:
            # Truncate text if too long
            text = text[:1500] 
            prompt = PROMPT_TEMPLATE.format(types_formatted=types_formatted, text=text)
            messages = [
                {"role": "system", "content": "Extract entities to JSON."},
                {"role": "user", "content": prompt}
            ]
            full_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            prompts.append(full_prompt)
        
        # Tokenize batch
        inputs = tokenizer(
            prompts, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=2048
        ).to(DEVICE)
        
        # Generate
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                temperature=0.1,
                pad_token_id=tokenizer.eos_token_id,
                use_cache=True
            )
        
        # Decode and parse
        input_len = inputs.input_ids.shape[1]
        generated_tokens = outputs[:, input_len:]
        decoded_outputs = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
        
        for output_str in decoded_outputs:
            entities, is_success = parse_llm_output(output_str)
            
            if not is_success:
                json_fail_count += 1
            elif not entities:
                empty_entities_count += 1
            
            total_entities += len(entities)
            for ent in entities:
                etype = ent.get("type", "other")
                etype = etype.lower().replace(" ", "_")
                if etype in entity_counts:
                    entity_counts[etype] += 1
                else:
                    entity_counts["other"] += 1

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            pbar.update(1)
            if not line.strip(): continue
            try:
                item = json.loads(line)
                texts = get_all_text_from_line(item, max_turns=max_turns)
                
                for t in texts:
                    total_tokens_approx += len(t.split())
                    batch_texts.append(t)
                    total_texts_analyzed += 1
                    
                    if len(batch_texts) >= batch_size:
                        process_batch(batch_texts)
                        batch_texts = []
                        
            except json.JSONDecodeError:
                continue
    
    # Process remaining
    if batch_texts:
        process_batch(batch_texts)
    
    pbar.close()
    
    # Calculate Statistics
    # Density: Entities per 100 tokens
    entity_density = (total_entities / total_tokens_approx * 100) if total_tokens_approx > 0 else 0
    
    # Distribution
    distribution = {k: (v / total_entities if total_entities > 0 else 0) for k, v in entity_counts.items()}
    
    results = {
        "domain": domain_name,
        "total_texts_analyzed": total_texts_analyzed,
        "total_tokens_approx": total_tokens_approx,
        "total_entities_found": total_entities,
        "entity_density_per_100_tokens": entity_density,
        "entity_counts": entity_counts,
        "entity_distribution": distribution,
        "metrics": {
            "json_fail_count": json_fail_count,
            "empty_entities_count": empty_entities_count,
            "json_fail_rate": (json_fail_count / total_texts_analyzed) if total_texts_analyzed > 0 else 0
        }
    }
    
    # Save
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"{domain_name}_entity_analysis.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f"Saved analysis to {output_file}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="S_data", help="Directory containing .jsonl files")
    parser.add_argument("--output_dir", type=str, default="domain_features/entity_analysis", help="Output directory")
    parser.add_argument("--model_path", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct", help="Path to model")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for inference")
    parser.add_argument("--max_turns", type=int, default=None, help="Max conversation turns to sample per dialogue. Default: All")
    args = parser.parse_args()

    # Set seeds for reproducibility
    random.seed(42)
    torch.manual_seed(42)

    print(f"Loading model from {args.model_path}...")
    print(f"Using device: {DEVICE}")
    print("Loading in FP32 as requested...")
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left" # Important for batch generation
    
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, 
        torch_dtype=torch.float32, # Explicitly use FP32
        device_map=DEVICE,
        trust_remote_code=True
    )
    model.eval()

    # Find all jsonl files
    files = glob.glob(os.path.join(args.data_dir, "*.jsonl"))
    if not files:
        # Try looking for files like "Game.jsonl" directly if not following pattern
        files = glob.glob(os.path.join(args.data_dir, "*.jsonl"))
    
    print(f"Found {len(files)} files in {args.data_dir}")

    for f in files:
        process_domain(model, tokenizer, f, args.output_dir, args.batch_size, args.max_turns)

if __name__ == "__main__":
    main()
