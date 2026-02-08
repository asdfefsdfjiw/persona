import json
import glob
import os
import argparse
import random
from typing import List, Dict

def process_file(file_path: str, domain_name: str) -> List[Dict]:
    """
    Extract ONLY QA pairs (Personalized Answer) from a single domain JSONL file.
    Output format: List of conversation dictionaries compatible with MultiDomainDataset.
    """
    extracted_data = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
                
                # We focus ONLY on "qa" list
                if "qa" in entry and isinstance(entry["qa"], list):
                    for qa_item in entry["qa"]:
                        # Extract Question and Personalized Answer
                        question = qa_item.get("question", "").strip()
                        p_answer = qa_item.get("personalized_answer", "").strip()
                        
                        # Only proceed if both fields exist
                        if question and p_answer:
                            extracted_data.append({
                                "domain": domain_name,
                                "conversations": [
                                    {
                                        "from": "human",
                                        "value": f"{question} <DOMAIN_FEATURE>"
                                    },
                                    {
                                        "from": "assistant",
                                        "value": p_answer
                                    }
                                ]
                            })
                            
            except json.JSONDecodeError:
                print(f"Warning: Failed to parse JSON line {line_num} in {file_path}")
                continue
                
    return extracted_data

def main():
    parser = argparse.ArgumentParser(description="Convert 20-domain JSONL data to Stage 1 Training Format")
    parser.add_argument("--input_dir", type=str, default="S_data", help="Directory containing .jsonl files")
    parser.add_argument("--output_file", type=str, default="training_data/stage1_training_data_v2.json", help="Output JSON path")
    args = parser.parse_args()
    
    # Ensure output dir exists
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    
    all_conversations = []
    
    # Find all jsonl files
    files = glob.glob(os.path.join(args.input_dir, "*.jsonl"))
    print(f"Found {len(files)} files in {args.input_dir}")
    
    domain_stats = {}
    
    for f in files:
        # Infer domain from filename: "Fitness_data.jsonl" -> "Fitness"
        filename = os.path.basename(f)
        domain_name = filename.replace("_data.jsonl", "").replace(".jsonl", "")
        
        # Exception handling for filenames
        if domain_name.startswith("._"): continue
        
        print(f"Processing domain: {domain_name}...")
        domain_data = process_file(f, domain_name)
        
        domain_stats[domain_name] = len(domain_data)
        all_conversations.extend(domain_data)
        
    print("\nData Extraction Stats:")
    for d, count in domain_stats.items():
        print(f"  - {d}: {count} pairs")
        
    print(f"\nTotal training samples: {len(all_conversations)}")
    
    # Shuffle for training
    random.shuffle(all_conversations)
    
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(all_conversations, f, indent=2)
        
    print(f"Saved processed data to {args.output_file}")

if __name__ == "__main__":
    main()
