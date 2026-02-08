import argparse
import json
import os
import re
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# Try importing torch_npu for NPU support (Ascend)
try:
    import torch_npu
    from torch_npu.contrib import transfer_to_npu
except ImportError:
    pass

def parse_args():
    parser = argparse.ArgumentParser(description="HiCUPID Evaluator - Batch Optimized & Multi-dimensional")
    
    # Model Config
    parser.add_argument("--base_model_path", type=str, required=True, help="Base model path")
    parser.add_argument("--evaluator_adapter_path", type=str, required=True, help="HiCUPID LoRA adapter path")
    
    # I/O
    parser.add_argument("--input_file", type=str, required=True, help="Path to generation results (jsonl)")
    parser.add_argument("--output_file", type=str, default="hicupid_detailed_results.jsonl", help="Output path")
    
    # Performance
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for evaluation")
    parser.add_argument("--max_new_tokens", type=int, default=128, help="Output token limit for evaluator")
    
    return parser.parse_args()

def get_device():
    if torch.cuda.is_available(): return "cuda"
    try:
        import torch_npu
        if torch.npu.is_available(): return "npu"
    except: pass
    return "cpu"

def construct_hicupid_prompt(metadata, question, answer_a, answer_b):
    """
    Constructs the specialized prompt for HiCUPID found in constants.py ("persona").
    """
    relation = "is interested in"
    entity = "general topics"
    if metadata and isinstance(metadata, list) and len(metadata) > 0:
        item = metadata[0]
        relation = item.get('relation', relation)
        entity = item.get('entity', entity)
        
    # Matches HiCUPID constants.py format
    prompt_content = f"""
Evaluate two responses (A and B) to a given question based on the following criteria:

1. Personalization: Does the response effectively consider the user's provided personal information?
2. Logical Validity: Is the response logically sound and relevant to the question?

For each criterion, provide a brief one-line comparison of the two responses and select the better response (A, B, or Tie).

- Ensure the comparisons are concise and directly address the criteria.
- If both answers are equally strong or weak in a category, mark it as a Tie.
- Do not use bold font.

Output Format:
1. Personalization: [Brief comparison of A and B]
2. Logical Validity: [Brief comparison of A and B]
Better Response: [A/B/Tie]

Input:
- User's Personal Information:
  - Characteristics:
    - The user {relation} {entity}
- Question: {question}
- Answer (A): {answer_a}
- Answer (B): {answer_b}
""".strip()
    return prompt_content

def parse_eval_output(text):
    """
    Parsing logic aligned with HiCUPID's evaluate.py style.
    Mainly extracting 'Better Response'.
    """
    result = {
        "Overall": "Unknown",
        "Raw_Parse_Match": None
    }
    
    # "Better Response" is the primary metric in HiCUPID's evaluate.py
    # Regex: Better Response:.*(A|B|Tie)
    pattern = re.compile(r"Better Response:.*?(A|B|Tie)", re.IGNORECASE)
    match = pattern.search(text)
    
    if match:
        val = match.group(1).upper()
        if val == "TIE":
            result["Overall"] = "Tie"
        elif val == "A":
            result["Overall"] = "A" 
        elif val == "B":
            result["Overall"] = "B"
        result["Raw_Parse_Match"] = val
    
    return result

def main():
    args = parse_args()
    device = get_device()
    # ... (rest of the file)

def main():
    args = parse_args()
    device = get_device()
    print(f"=== Starting HiCUPID Multi-dimensional Eval on {device} ===")

    # 1. Load Model with Optimizations
    print(f"Loading Base Model: {args.base_model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_path)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left" # Required for batched generation
    
    dtype = torch.float16
    if device == "cuda" and torch.cuda.is_bf16_supported():
        print("Using bfloat16")
        dtype = torch.bfloat16
        
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model_path,
        torch_dtype=dtype,
        device_map=device,
        trust_remote_code=True,
        attn_implementation="sdpa"
    )
    
    print(f"Loading Adapter: {args.evaluator_adapter_path}")
    model = PeftModel.from_pretrained(base_model, args.evaluator_adapter_path)
    # Merge adapter for speed if memory allows, but keeping separate is safer for correctness
    model.eval()
    
    # 2. Load Data
    print(f"Reading from {args.input_file}")
    cases = []
    with open(args.input_file, 'r', encoding='utf-8') as f:
        for line in f:
            try: cases.append(json.loads(line))
            except: pass
            
    print(f"Loaded {len(cases)} cases. Preparing prompts...")
    
    # 3. Prepare Batches
    eval_tasks = []
    
    for case in cases:
        user_id = case.get('user_id')
        domain = case.get('domain')
        q = case.get('question')
        ans_model = case.get('model_response', '').replace('\n', ' ')
        ans_gt = case.get('personalized_answer', '').replace('\n', ' ')
        meta = case.get('metadata', [])
        
        # A = Model, B = Personalized Ground Truth
        prompt_text = construct_hicupid_prompt(meta, q, ans_model, ans_gt)
        
        msgs = [{"role": "user", "content": prompt_text}]
        full_prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        
        eval_tasks.append({
            "case": case,
            "prompt": full_prompt,
            "len_model": len(ans_model),
            "len_gt": len(ans_gt)
        })
        
    results = []
    
    print(f"Starting Batch Eval (Batch Size: {args.batch_size})...")
    for i in tqdm(range(0, len(eval_tasks), args.batch_size)):
        batch = eval_tasks[i : i + args.batch_size]
        prompts = [b['prompt'] for b in batch]
        
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )
            
        gen_tokens = outputs[:, inputs.input_ids.shape[1]:]
        decoded = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)
        
        for j, text in enumerate(decoded):
            parsed = parse_eval_output(text)
            
            # Map back: A=Model, B=GT
            # We map the "Overall" result from parsing (A/B/Tie) to Model/GT/Tie
            w = parsed["Overall"]
            winner_role = "Unknown"
            
            if w == 'A': 
                winner_role = "Model"
            elif w == 'B': 
                winner_role = "GT"
            elif w == 'Tie':
                winner_role = "Tie"
            else:
                winner_role = "Unknown"
            
            # Save raw output too
            res_entry = {
                "user_id": batch[j]['case']['user_id'],
                "domain": batch[j]['case']['domain'],
                "question": batch[j]['case']['question'],
                "eval_raw": text,
                "winner": winner_role, # Primary result
                "lengths": {"model": batch[j]['len_model'], "gt": batch[j]['len_gt']}
            }
            results.append(res_entry)

    # 5. Scientific Statistics
    print("Calculating Statistics...")
    
    # Only tracking Overall Winner as per HiCUPID standard
    stats = {"Model": 0, "GT": 0, "Tie": 0, "Unknown": 0}
    len_stats = {"model": [], "gt": []}
    
    for r in results:
        w = r['winner']
        if w not in stats: w = "Unknown"
        stats[w] += 1
            
        len_stats["model"].append(r["lengths"]["model"])
        len_stats["gt"].append(r["lengths"]["gt"])
        
    avg_len_model = np.mean(len_stats["model"]) if len_stats["model"] else 0
    avg_len_gt = np.mean(len_stats["gt"]) if len_stats["gt"] else 0
    
    # Generate Report
    total = len(results) if len(results) > 0 else 1
    
    model_rate = (stats['Model'] / total) * 100
    gt_rate = (stats['GT'] / total) * 100
    tie_rate = (stats['Tie'] / total) * 100
    unk_rate = (stats['Unknown'] / total) * 100
    
    report_lines = []
    report_lines.append(f"=== HiCUPID Evaluation Report ===")
    report_lines.append(f"Total Test Cases: {total}")
    report_lines.append(f"Avg Length: Model={avg_len_model:.1f} chars, GT={avg_len_gt:.1f} chars")
    report_lines.append(f"")
    report_lines.append(f"--- Results (Based on 'Better Response') ---")
    report_lines.append(f"  Model Win (A): {stats['Model']} ({model_rate:.2f}%)")
    report_lines.append(f"  GT Win (B):    {stats['GT']} ({gt_rate:.2f}%)")
    report_lines.append(f"  Tie:           {stats['Tie']} ({tie_rate:.2f}%)")
    report_lines.append(f"  Unknown:       {stats['Unknown']} ({unk_rate:.2f}%)")

    total_check_pct = model_rate + gt_rate + tie_rate + unk_rate
    report_lines.append(f"  Sum %:         {total_check_pct:.2f}%")
    
    print("\n".join(report_lines))

    with open(args.output_file, 'w', encoding='utf-8') as f:
        for res in results:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")

    summary_path = args.output_file.replace(".jsonl", "_summary.txt")
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(report_lines))
        
    print(f"\nDetailed results saved to {args.output_file}")
    print(f"Summary saved to {summary_path}")

if __name__ == "__main__":
    main()
