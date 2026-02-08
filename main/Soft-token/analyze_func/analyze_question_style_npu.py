import os
import json
import glob
import argparse
import torch
import time
import random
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

# 1. Wh-Questions (What, How, Why, Who, Where, When)
# 2. Yes/No Questions (Are there, Do you, Is it)
# 3. Request/Command (Could you, Please, Tell me)
# 4. Context-First (Statement + Question)
# 5. Statement (Implicit Request)
# 6. Confirmation (So you mean..., Right?)
# 7. Alternative/Choice (A or B?)
# 8. Other

QUESTION_TYPES = [
    "What_Question",          # What are/is...
    "How_Question",           # How can I/do you...
    "Why_Question",           # Why is/does...
    "YesNo_Question",         # Are there/Do you/Is it...
    "Polite_Request",         # Could you/Can you/Please...
    "Context_First_Query",    # [Statement]. [Question]?
    "Statement_As_Query",     # I want to know... / I'm looking for...
    "Confirmation_Check",     # So that means...? / Right?
    "Alternative_Choice",     # Should I do A or B?
    "Other"
]

PROMPT_TEMPLATE = """
Analyze the user's input and classify its phrasing style into exactly ONE of these categories:
{types}

User Input: "{text}"

Definitions:
- What_Question: Starts with or focuses on "What".
- How_Question: Starts with or focuses on "How".
- Why_Question: Starts with or focuses on "Why".
- YesNo_Question: Questions answerable by Yes/No (Are there, Is it, Do you).
- Polite_Request: Requests starting with "Could you", "Can you", "Please".
- Context_First_Query: Provides context/statement first, then asks a question.
- Statement_As_Query: Not a question form, but implies a request (e.g., "I need help with...").
- Confirmation_Check: Checking understanding (e.g., "So you mean...").
- Alternative_Choice: Asking to choose between options.

Output JSON format: {{"type": "Category_Name"}}
JSON Output:
"""

def parse_type_output(output_text):
    parsed_type = None
    is_json = False
    
    try:
        start_idx = output_text.find('{')
        end_idx = output_text.rfind('}')
        
        if start_idx != -1 and end_idx != -1:
            json_str = output_text[start_idx : end_idx + 1]
            data = json.loads(json_str)
            if "type" in data:
                parsed_type = data["type"]
                is_json = True
    except Exception:
        pass
    
    if not parsed_type:
        for qtype in QUESTION_TYPES:
            if qtype.lower() in output_text.lower():
                parsed_type = qtype
                break
    
    final_type = "Other"
    if parsed_type:
        for valid_type in QUESTION_TYPES:
            if valid_type.lower() == parsed_type.lower():
                final_type = valid_type
                break
            
    return final_type, is_json

def get_user_text_from_line(data_item, max_turns=None):
    texts = []
    
    if "dialogues" in data_item:
        for dialogue in data_item["dialogues"]:
            if "conversation" in dialogue:
                user_turns = [t["text"] for t in dialogue["conversation"] 
                              if t.get("speaker") == "user" and t.get("text", "").strip()]
                
                if max_turns is not None and max_turns > 0 and len(user_turns) > max_turns:
                    user_turns = random.sample(user_turns, max_turns)
                
                texts.extend(user_turns)

    if "qa" in data_item:
        for qa_item in data_item["qa"]:
            if "question" in qa_item:
                texts.append(qa_item["question"])
                
    return texts

def process_domain(model, tokenizer, file_path, output_dir, batch_size=16, max_turns=None):
    domain_name = os.path.basename(file_path).replace("_data.jsonl", "").replace(".jsonl", "")
    
    if domain_name in EXCLUDED_DOMAINS:
        print(f"Skipping excluded domain: {domain_name}")
        return

    print(f"Processing domain: {domain_name}")
    
    # Stats
    type_counts = {t: 0 for t in QUESTION_TYPES}
    total_queries = 0
    json_fail_count = 0
    
    # Streaming Processing
    current_batch_texts = []
    
    # Helper function to process a batch
    def run_batch(batch_texts):
        nonlocal total_queries, json_fail_count
        
        # Construct prompts
        prompts = []
        for text in batch_texts:
            text = text[:512] 
            prompt = PROMPT_TEMPLATE.format(types=QUESTION_TYPES, text=text)
            messages = [
                {"role": "system", "content": "Classify question style. Output JSON."},
                {"role": "user", "content": prompt}
            ]
            full_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            prompts.append(full_prompt)
        
        # Tokenize
        inputs = tokenizer(
            prompts, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=1024 
        ).to(DEVICE)
        
        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=32, # Short output
                do_sample=False,
                temperature=0.1,
                pad_token_id=tokenizer.eos_token_id,
                use_cache=True
            )
        
        # Decode
        input_len = inputs.input_ids.shape[1]
        generated_tokens = outputs[:, input_len:]
        decoded_outputs = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
        
        # Parse
        for output_str in decoded_outputs:
            qtype, is_json = parse_type_output(output_str)
            type_counts[qtype] += 1
            total_queries += 1
            if not is_json:
                json_fail_count += 1

    # Main Loop
    pbar = tqdm(desc=f"Analyzing {domain_name}", unit="sample")
    start_time = time.time()
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            try:
                item = json.loads(line)
                texts = get_user_text_from_line(item, max_turns=max_turns)
                
                for text in texts:
                    current_batch_texts.append(text)
                    
                    if len(current_batch_texts) >= batch_size:
                        run_batch(current_batch_texts)
                        pbar.update(len(current_batch_texts))
                        current_batch_texts = []
                        
                        # Speed report
                        if total_queries > 0 and (total_queries // batch_size) % 10 == 0:
                            elapsed = time.time() - start_time
                            speed = total_queries / elapsed
                            pbar.set_postfix({"speed": f"{speed:.2f} samples/s", "fail": json_fail_count})
                            
            except json.JSONDecodeError:
                continue
    
    # Process remaining
    if current_batch_texts:
        run_batch(current_batch_texts)
        pbar.update(len(current_batch_texts))
        
    pbar.close()
    
    # Distribution
    distribution = {k: (v / total_queries if total_queries > 0 else 0) for k, v in type_counts.items()}
    other_ratio = type_counts["Other"] / total_queries if total_queries > 0 else 0
    json_fail_ratio = json_fail_count / total_queries if total_queries > 0 else 0
    
    results = {
        "domain": domain_name,
        "total_user_queries": total_queries,
        "question_type_counts": type_counts,
        "question_type_distribution": distribution,
        "metrics": {
            "other_ratio": other_ratio,
            "json_fail_ratio": json_fail_ratio,
            "json_fail_count": json_fail_count
        }
    }
    
    # Save
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"{domain_name}_question_style_analysis.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f"Saved analysis to {output_file}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="S_data", help="Directory containing .jsonl files")
    parser.add_argument("--output_dir", type=str, default="domain_features/question_style_analysis", help="Output directory")
    parser.add_argument("--model_path", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct", help="Path to model")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--max_turns", type=int, default=None, help="Max user turns to sample per dialogue")
    args = parser.parse_args()

    # Set seeds for reproducibility
    random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    print(f"Loading model from {args.model_path}...")
    print(f"Using device: {DEVICE}")
    print("Loading in FP32...")
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    
    # Optimized Model Loading (No device_map, explicit .to(device))
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, 
        torch_dtype=torch.float32,
        trust_remote_code=True
    )
    model.to(DEVICE)
    model.eval()

    files = glob.glob(os.path.join(args.data_dir, "*.jsonl"))
    if not files:
        files = glob.glob(os.path.join(args.data_dir, "*.jsonl"))
    
    print(f"Found {len(files)} files in {args.data_dir}")

    for f in files:
        process_domain(model, tokenizer, f, args.output_dir, args.batch_size, args.max_turns)

if __name__ == "__main__":
    main()
