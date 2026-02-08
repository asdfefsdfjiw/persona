import json
import torch
from torch.utils.data import Dataset
import os
import glob
import logging

class MultiDomainUserDataset(Dataset):
    def __init__(self, data_path, mode='train', target_domain=None):
        """
        data_path: Directory containing 25domain .jsonl files.
        Format per line:
        {
            "user_id": int,
            "dialogues": [
                {
                    "dialogue_id": int,
                    "conversation": [{"speaker": "user", "text": "..."}, {"speaker": "assistant", "text": "..."}]
                }
            ],
            "qa": [
                {
                    "question": "...", 
                    "personalized_answer": "...", 
                    "general_answer": "..."
                }
            ],
            "metadata": [...]
        }
        """
        self.data = []
        self.mode = mode
        self.target_domain = target_domain
        self.excluded_domains = {'Politics', 'Music', 'Finance', 'Beauty', 'Food'}
        
        self.load_data(data_path)
        
    def load_data(self, data_dir):
        file_patterns = os.path.join(data_dir, "*.jsonl")
        files = glob.glob(file_patterns)
        
        if not files:
            print(f"Warning: No .jsonl files found in {data_dir}")
            return

        print(f"Scanning {len(files)} files in {data_dir}...")
        
        for file_path in files:
            domain_name = os.path.splitext(os.path.basename(file_path))[0]
            
            # Domain Filtering Logic
            if self.target_domain:
                # If target specified, ONLY load that domain
                if domain_name != self.target_domain:
                    continue
            else:
                # If no target, EXCLUDE specific domains (for LODO training)
                if domain_name in self.excluded_domains:
                    continue
            
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f):
                    try:
                        entry = json.loads(line)
                        qa_list = entry.get('qa', [])
                        
                        # We need valid QA pairs to train
                        if not qa_list:
                            continue
                            
                        # 1. Parse Dialogues -> Flatten to History
                        full_history = []
                        dialogues = entry.get('dialogues', [])
                        for dlg in dialogues:
                            conv = dlg.get('conversation', [])
                            for turn in conv:
                                speaker = turn.get('speaker', 'unknown')
                                text = turn.get('text', '')
                                full_history.append({'role': speaker, 'content': text})
                        
                        if not full_history:
                            continue

                        # 2. Split for Stability (History A vs History B)
                        # Logic: History A is the "Past" used to infer preference. 
                        # History B is recent history or validation set for stability.
                        # We split 80/20.
                        split_idx = int(len(full_history) * 0.8)
                        if split_idx == 0: 
                             # If very short, A=Full, B=Last Turn (Pseudo)
                             split_idx = max(1, len(full_history) - 1)
                        
                        history_A = full_history[:split_idx]
                        history_B = full_history[split_idx:]
                        
                        # Fallback if B is empty (rare but possible with weird rounding)
                        if not history_B:
                            history_B = history_A[-1:]

                        formatted_hist_a = self.format_history(history_A, domain_name)
                        formatted_hist_b = self.format_history(history_B, domain_name)

                        # 3. Create Sample from QA
                        for qa_item in qa_list:
                            query = qa_item.get('question', "")
                            y_pos = qa_item.get('personalized_answer', "")
                            y_neg = qa_item.get('general_answer', "")
                            
                            if not query or not y_pos:
                                continue
                                
                            self.data.append({
                                'user_id': entry.get('user_id'),
                                'domain': domain_name,
                                'history_a': formatted_hist_a,
                                'history_b': formatted_hist_b,
                                'query': query,
                                'y_pos': y_pos,
                                'y_neg': y_neg
                            })
                            
                    except json.JSONDecodeError as e:
                        print(f"Error parsing line {line_num} in {file_path}: {e}")
                        continue
        
        print(f"Loaded {len(self.data)} samples total.")

    def format_history(self, history_list, domain):
        """
        Converts list of dicts to a string for LLM input.
        Format: "Domain: [D] | Role: [user/assistant] | Content: [C]"
        """
        lines = []
        for item in history_list:
            role = item['role']
            content = item['content']
            lines.append(f"Domain: {domain} | Role: {role} | Content: {content}")
        return "\n".join(lines)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def collate_fn(batch):
    return {
        'history_a': [b['history_a'] for b in batch],
        'history_b': [b['history_b'] for b in batch],
        'query': [b['query'] for b in batch],
        'y_pos': [b['y_pos'] for b in batch],
        'y_neg': [b['y_neg'] for b in batch],
        'domain': [b['domain'] for b in batch]
    }
