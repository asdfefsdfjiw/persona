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

# ==============================
# NPU Adapter & Optimization
# ==============================
try:
    import torch_npu
    from torch_npu.contrib import transfer_to_npu
    print("★ Detected Huawei Ascend NPU - Enabled torch_npu")
    DEVICE = torch.device("npu:0")
    
    # NPU 性能优化：关闭 JIT 编译以支持动态 Shape，减少编译开销
    torch.npu.set_compile_mode(jit_compile=False) 
    print("★ NPU Optimization: jit_compile=False (Dynamic Shape Support)")
except ImportError:
    if torch.cuda.is_available():
        DEVICE = torch.device("cuda:0")
        print("★ Using CUDA GPU")
    else:
        DEVICE = torch.device("cpu")
        print("★ Using CPU")

# ==============================
# Config
# ==============================
EXCLUDED_DOMAINS = {"Politics", "Music", "Finance", "Beauty", "Food"}

# 优化后的 15 类意图
INTENT_TYPES = [
    "Information_Seeking",  # 询问事实、定义
    "How_To_Instruction",   # 询问步骤、方法
    "Troubleshooting",      # 解决问题、报错
    "Recommendation",       # 寻求推荐
    "Comparison",           # 比较 A vs B
    "Explanation",          # 解释原理、原因
    "Planning",             # 制定计划
    "Creative_Assistance",  # 创作、头脑风暴
    "Opinion_Feedback",     # 询问观点、评价
    "Learning_Education",   # 学习技能
    "Social_ChitChat",      # 闲聊
    "Analysis_Evaluation",  # 分析现状、利弊
    "Location_Navigation",  # 询问地点 (Urban相关)
    "Motivation_Support",   # 寻求鼓励
    "Other"                 # 其他
]

# 简化的 Prompt，强制模型只输出 JSON
PROMPT_TEMPLATE = """
Classify the user's intent into exactly ONE of these categories:
{types_formatted}

User Query: "{text}"

Output JSON format: {{"intent": "Category_Name"}}
JSON Output:
"""

def parse_intent_output(output_text):
    """解析 LLM 输出的 Intent，返回 (intent, is_json_success)"""
    parsed_intent = None
    is_json = False
    
    # 1. Try JSON parsing
    try:
        # 寻找 JSON 结构
        start_idx = output_text.find('{')
        end_idx = output_text.rfind('}')
        
        if start_idx != -1 and end_idx != -1:
            json_str = output_text[start_idx : end_idx + 1]
            data = json.loads(json_str)
            if "intent" in data:
                parsed_intent = data["intent"]
                is_json = True
    except Exception:
        pass
    
    # 2. Fallback: String matching
    if not parsed_intent:
        for intent in INTENT_TYPES:
            if intent.lower() in output_text.lower():
                parsed_intent = intent
                break
    
    # 3. Strict Validation & Normalization
    final_intent = "Other"
    if parsed_intent:
        for valid_intent in INTENT_TYPES:
            if valid_intent.lower() == parsed_intent.lower():
                final_intent = valid_intent
                break
            # Fuzzy match for valid intent
            elif valid_intent.lower() in parsed_intent.lower():
                final_intent = valid_intent
                break
                
    return final_intent, is_json

def get_user_text_from_line(data_item, max_turns=None):
    """只提取用户侧的文本"""
    texts = []
    
    # 1. Conversations (User only)
    if "dialogues" in data_item:
        for dialogue in data_item["dialogues"]:
            if "conversation" in dialogue:
                # 筛选 speaker 为 user 的文本
                user_turns = [t["text"] for t in dialogue["conversation"] 
                              if t.get("speaker") == "user" and t.get("text", "").strip()]
                
                # 随机采样
                if max_turns is not None and max_turns > 0 and len(user_turns) > max_turns:
                    user_turns = random.sample(user_turns, max_turns)
                
                texts.extend(user_turns)
    
    # 2. QA (Question only)
    if "qa" in data_item:
        for qa_item in data_item["qa"]:
            if "question" in qa_item:
                texts.append(qa_item["question"])
                
    return texts

def process_domain(model, tokenizer, file_path, output_dir, batch_size=8, max_turns=None):
    domain_name = os.path.basename(file_path).replace("_data.jsonl", "").replace(".jsonl", "")
    
    if domain_name in EXCLUDED_DOMAINS:
        print(f"Skipping excluded domain: {domain_name}")
        return

    print(f"Processing domain: {domain_name}")
    
    # Stats
    intent_counts = {t: 0 for t in INTENT_TYPES}
    total_intents = 0
    json_fail_count = 0
    
    # Format types for prompt (bullet points)
    types_formatted = "\n".join([f"- {t}" for t in INTENT_TYPES])
    
    # Streaming Processing
    current_batch_texts = []
    
    # Helper function to process a batch
    def run_batch(batch_texts):
        nonlocal total_intents, json_fail_count
        
        # Construct prompts
        prompts = []
        for text in batch_texts:
            # 截断过长的用户输入，意图分类通常不需要太长上下文
            text = text[:512] 
            prompt = PROMPT_TEMPLATE.format(types_formatted=types_formatted, text=text)
            messages = [
                {"role": "system", "content": "You are an intent classifier. Output only JSON."},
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
            max_length=1024 # 意图分类不需要太长 Context
        ).to(DEVICE)
        
        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=32, # 意图分类输出很短，32 tokens 足够，极大提升速度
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
            intent, is_json = parse_intent_output(output_str)
            intent_counts[intent] += 1
            total_intents += 1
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
                        if total_intents > 0 and (total_intents // batch_size) % 10 == 0:
                            elapsed = time.time() - start_time
                            speed = total_intents / elapsed
                            pbar.set_postfix({"speed": f"{speed:.2f} samples/s", "fail": json_fail_count})
                            
            except json.JSONDecodeError:
                continue
    
    # Process remaining
    if current_batch_texts:
        run_batch(current_batch_texts)
        pbar.update(len(current_batch_texts))
        
    pbar.close()
    
    # Distribution
    distribution = {k: (v / total_intents if total_intents > 0 else 0) for k, v in intent_counts.items()}
    other_ratio = intent_counts["Other"] / total_intents if total_intents > 0 else 0
    json_fail_ratio = json_fail_count / total_intents if total_intents > 0 else 0
    
    results = {
        "domain": domain_name,
        "total_user_queries": total_intents,
        "intent_counts": intent_counts,
        "intent_distribution": distribution,
        "metrics": {
            "other_ratio": other_ratio,
            "json_fail_ratio": json_fail_ratio,
            "json_fail_count": json_fail_count
        }
    }
    
    # Save
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"{domain_name}_intent_analysis.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f"Saved analysis to {output_file}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="S_data", help="Directory containing .jsonl files")
    parser.add_argument("--output_dir", type=str, default="domain_features/intent_analysis", help="Output directory")
    parser.add_argument("--model_path", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct", help="Path to model")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size (can be larger for short intent tasks)")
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
