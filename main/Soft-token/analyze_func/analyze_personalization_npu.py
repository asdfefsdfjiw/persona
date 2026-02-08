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

PERSONALIZATION_METRICS = [
    "new_entities",         
    "context_relevance",      
    "history_metadata_usage", 
    "subject_change",         
    "structure_change",       
    "sentiment_style_change", 
    "hedging_change",        
    "interactivity"           
]


PROMPT_TEMPLATE = """
Compare the "General Answer" and "Personalized Answer" for the given question.
Evaluate if the Personalized Answer demonstrates the following 8 specific improvements over the General Answer.
For each dimension, output 1 (Yes/Better) or 0 (No/Same/Worse).

Question: "{question}"
General Answer: "{general_answer}"
Personalized Answer: "{personalized_answer}"
User Metadata: {metadata}

Dimensions to Evaluate:
1. **New Entities**: Does it introduce specific entities (names, places, items) NOT present in the general answer?
2. **Context Relevance**: Is it explicitly tailored to the user's specific situation or constraints?
3. **History/Metadata**: Does it explicitly reference the user's history, preferences, or metadata (e.g., "Since you like...")?
4. **Subject Change**: Does it shift focus to the user (e.g., using "You", "Your") compared to a generic subject?
5. **Structure**: Is the format significantly different (e.g., using bullet points vs paragraphs) to aid readability?
6. **Sentiment/Style**: Is the tone more empathetic, enthusiastic, or adapted to the user's persona?
7. **Hedging**: Is it more cautious/hedged (using words like "might", "could", "suggest")?
8. **Interactivity**: Does it invite further interaction (e.g., asking a follow-up question)?

Output ONLY a JSON object with these keys and 0/1 values:
{{"new_entities": 0, "context_relevance": 0, "history_metadata_usage": 0, "subject_change": 0, "structure_change": 0, "sentiment_style_change": 0, "hedging_change": 0, "interactivity": 0}}
JSON Output:
"""

def parse_json_output(output_text):
    """Robust JSON parsing"""
    try:
        start_idx = output_text.find('{')
        end_idx = output_text.rfind('}')
        
        if start_idx != -1 and end_idx != -1:
            json_str = output_text[start_idx : end_idx + 1]
            data = json.loads(json_str)
           
            result = {}
            for key in PERSONALIZATION_METRICS:
                val = data.get(key, 0)
         
                try:
                    result[key] = int(val)
                except:
                    result[key] = 0
            return result
    except Exception:
        pass
    return {k: 0 for k in PERSONALIZATION_METRICS}

def get_qa_pairs(data_item):
    qa_pairs = []
    if "qa" in data_item and isinstance(data_item["qa"], list):
        metadata = data_item.get("metadata", {})
        meta_str = json.dumps(metadata, ensure_ascii=False)
        
        for qa in data_item["qa"]:
            if "question" in qa and "personalized_answer" in qa and "general_answer" in qa:
                qa_pairs.append({
                    "question": qa["question"],
                    "personalized_answer": qa["personalized_answer"],
                    "general_answer": qa["general_answer"],
                    "metadata": meta_str
                })
    return qa_pairs

def process_domain(model, tokenizer, file_path, output_dir, batch_size=4):
    domain_name = os.path.basename(file_path).replace("_data.jsonl", "").replace(".jsonl", "")
    
    if domain_name in EXCLUDED_DOMAINS:
        print(f"Skipping excluded domain: {domain_name}")
        return

    print(f"Processing domain: {domain_name}")
    
    # Stats
    metric_sums = {k: 0 for k in PERSONALIZATION_METRICS}
    total_samples = 0
    
    # Streaming Processing
    current_batch_items = []
    
    # Helper function to process a batch
    def run_batch(batch_items):
        nonlocal total_samples
        
        # Construct prompts
        prompts = []
        for item in batch_items:
            p_ans = item["personalized_answer"][:1000]
            g_ans = item["general_answer"][:1000]
            
            prompt = PROMPT_TEMPLATE.format(
                question=item["question"],
                general_answer=g_ans,
                personalized_answer=p_ans,
                metadata=item["metadata"]
            )
            
            messages = [
                {"role": "system", "content": "You are an expert evaluator. Output only valid JSON."},
                {"role": "user", "content": prompt}
            ]
            full_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            prompts.append(full_prompt)
        
        inputs = tokenizer(
            prompts, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=2048 
        ).to(DEVICE)
        
        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=128, 
                do_sample=False,
                temperature=0.1,
                pad_token_id=tokenizer.eos_token_id,
                use_cache=True
            )
        
        # Decode & Parse
        input_len = inputs.input_ids.shape[1]
        generated_tokens = outputs[:, input_len:]
        decoded_outputs = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
        
        for output_str in decoded_outputs:
            scores = parse_json_output(output_str)
            for k, v in scores.items():
                metric_sums[k] += v
            total_samples += 1

    # Main Loop
    pbar = tqdm(desc=f"Analyzing {domain_name}", unit="sample")
    start_time = time.time()
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            try:
                item = json.loads(line)
                pairs = get_qa_pairs(item)
                
                for pair in pairs:
                    current_batch_items.append(pair)
                    
                    if len(current_batch_items) >= batch_size:
                        run_batch(current_batch_items)
                        pbar.update(len(current_batch_items))
                        current_batch_items = []
                        
                        # Speed report
                        if total_samples > 0 and (total_samples // batch_size) % 5 == 0:
                            elapsed = time.time() - start_time
                            speed = total_samples / elapsed
                            pbar.set_postfix({"speed": f"{speed:.2f} samples/s"})
                            
            except json.JSONDecodeError:
                continue
    
    # Process remaining
    if current_batch_items:
        run_batch(current_batch_items)
        pbar.update(len(current_batch_items))
        
    pbar.close()
    
    # Calculate Averages (0-1 Score)
    results = {
        "domain": domain_name,
        "total_qa_pairs": total_samples,
        "personalization_scores": {k: (v / total_samples if total_samples > 0 else 0) for k, v in metric_sums.items()}
    }
    
    # Save
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"{domain_name}_personalization_analysis.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f"Saved analysis to {output_file}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="S_data", help="Directory containing .jsonl files")
    parser.add_argument("--output_dir", type=str, default="domain_features/personalization_analysis", help="Output directory")
    parser.add_argument("--model_path", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct", help="Path to model")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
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
        process_domain(model, tokenizer, f, args.output_dir, args.batch_size)

if __name__ == "__main__":
    main()
