
import json
import os
import random
import torch

class LLMTaskLoader:
    def __init__(self, config, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        
        self.train_domains = [
            'Animal', 'Art', 'Book', 'Car', 'Cooking_and_Baking', 
            'Electronics', 'Environment', 'Family', 'Fashion', 'Fitness', 
            'Forms_of_Living', 'Game', 'Major', 'Movie', 'Religion', 
            'Self-improvement', 'Social_Media', 'Sports', 'Technology', 'Travel'
        ]
        
        self.global_prefs = self._load_global_prefs()
        self.transferred_prefs = self._load_transferred_prefs() # [Update] Load Transferred Prefs
        self.domain_cache = {}

    def _load_transferred_prefs(self):

        if not self.config.use_transferred_pref:
            return {}
        
        all_prefs = {}
        base_dir = self.config.transferred_pref_path
        
        if not os.path.exists(base_dir):
            print(f"Warning: Transferred Pref dir {base_dir} not found.")
            return {}
            
        print(f"Loading Transferred Prefs from directory: {base_dir}...")

        loaded_count = 0
        for filename in os.listdir(base_dir):
            if filename.endswith("_transferred_preferences.jsonl"):

                domain = filename.replace("_transferred_preferences.jsonl", "")
                

                domain_prefs = {}
                file_path = os.path.join(base_dir, filename)
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        for line in f:
                            try:
                                obj = json.loads(line)
                                uid = obj.get('user_id')
                                # Data Format: {"user_id": 35, "inferred_preferences": "...", ...}
                                text = obj.get('inferred_preferences', '').strip()
                                if uid and text:
                                    domain_prefs[str(uid)] = text
                                    domain_prefs[int(uid)] = text
                            except: continue
                except Exception as e:
                    print(f"Error loading {filename}: {e}")
                    continue
                
                if domain_prefs:
                    all_prefs[domain] = domain_prefs
                    loaded_count += 1
                    
        print(f"Loaded transferred preferences for {loaded_count} domains.")
        return all_prefs

    def _load_global_prefs(self):
        if not self.config.use_global_pref:
            print("Global Preference disabled.")
            return {}
            
        prefs = {}
        path = self.config.global_pref_path
        if not os.path.exists(path):
            print(f"Warning: Global Pref file {path} not found.")
            return {}
            
        print(f"Loading Global Prefs from {path}...")
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    uid = obj.get('user_id')
                    text = ""
                    
                    if 'GP_CORE' in obj and 'GP_FLEX' in obj:

                        core = obj['GP_CORE'].replace('\n', ' ').strip()
                        flex = obj['GP_FLEX'].replace('\n', ' ').strip()
                        text = f"Core Values: {core} Flexibility: {flex}"
                    else:
                        text = obj.get('generated_preference', obj.get('preference', ''))
                        
                    if uid is not None:
                        prefs[str(uid)] = text 
                        prefs[int(uid)] = text
                except Exception as e:
                    # print(f"Error parse line: {e}")
                    continue
        print(f"Loaded {len(prefs)} global preferences.")
        return prefs

    def _load_domain_file(self, domain):

        if domain in self.domain_cache:
            return self.domain_cache[domain]
            
        file_path = os.path.join(self.config.data_dir, f"{domain}.jsonl")
        print(f"Loading domain data: {domain}...")
        
        data = []
        if os.path.exists(file_path):
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        data.append(json.loads(line))
                    except:
                        pass
        else:
            print(f"Error: File {file_path} not found.")
            
        self.domain_cache[domain] = data
        return data

    def get_random_task(self):

        domain = random.choice(self.train_domains)
        users_data = self._load_domain_file(domain)
        
        if not users_data: return None

        valid_users = [u for u in users_data if u.get('dialogues') and u.get('qa')]
        if not valid_users: return None
        
        user_obj = random.choice(valid_users)
        user_id = user_obj['user_id']
        
        
        parts = []
        # Base Llama 3 System Header
        parts.append("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n")
        
        # 1. Role Definition
        parts.append(f"# Role & Context\nYou are a personalized AI assistant specialized in the \"{domain}\" domain. Use the user's profile and domain knowledge to answer.")
        
        # 2. Global Preference (User's General Profile)
        g_pref = self.global_prefs.get(user_id, "")
        if self.config.use_global_pref and g_pref:
            parts.append(f"\n# User Profile (Global)\nThe user has the following core values and behavioral preferences:\n{g_pref}")
            
        # 3. Transferred Preference (Collaborative Knowledge)

        t_pref = ""
        if self.config.use_transferred_pref:
            if domain in self.transferred_prefs and user_id in self.transferred_prefs[domain]:
                 t_pref = self.transferred_prefs[domain][user_id]
            
            if t_pref:
                parts.append(f"\n# Community Context (Collaborative Transfer)\nSimilar users in this domain ({domain}) tend to be interested in:\n{t_pref}")

        parts.append(f"\n# Domain Knowledge Injection\n(Internal Note: Domain-specific Soft-Tokens have been injected into your embedding space to provide expert knowledge about {domain}.)")
            
        parts.append("<|eot_id|>")
        
        sys_prompt = "\n".join(parts) # Use newlines for structure
        
        # Metadata for Logging
        metadata = {
            "domain": domain,
            "user_id": user_id,
            "components_used": {
                "global_pref": bool(self.config.use_global_pref and g_pref),
                "transferred_pref": bool(self.config.use_transferred_pref and t_pref),
                "soft_token": self.config.use_domain_soft_token
            },
            "system_prompt_snapshot": sys_prompt,
            "global_pref_text": g_pref if self.config.use_global_pref else "N/A",
            "transferred_pref_text": t_pref if self.config.use_transferred_pref else "N/A"
        }
        

        dialogue = user_obj['dialogues'][0]['conversation']

        assist_indices = [i for i, x in enumerate(dialogue) if x['speaker'] == 'assistant']
        
        if len(assist_indices) < self.config.k_shot:
            selected_indices = assist_indices
        else:
            selected_indices = random.sample(assist_indices, self.config.k_shot)
            
        support_samples = []
        for idx in selected_indices:
            # Context: System + Chat History[:idx]
            context_str = sys_prompt + self._format_history(dialogue[:idx])
            # Target: Assistant Reply
            reply_str = f"<|start_header_id|>assistant<|end_header_id|>\n\n{dialogue[idx]['text']}<|eot_id|>"
            
            support_samples.append((context_str, reply_str))
            
        qa_list = user_obj['qa']
        if not qa_list: return None
        
        q_k = min(len(qa_list), self.config.q_query)
        selected_qas = random.sample(qa_list, q_k)
        
        query_samples = []
        for qa in selected_qas:
            # Context: System + Question
            q_text = qa['question']
            target_text = qa['personalized_answer']
            
            input_str = sys_prompt + f"<|start_header_id|>user<|end_header_id|>\n\n{q_text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            ans_str = target_text + "<|eot_id|>"
            
            query_samples.append((input_str, ans_str))
            
        # Tokenize
        # Return metadata as 4th element
        return domain, self._tokenize(support_samples), self._tokenize(query_samples), metadata

    def _format_history(self, history):
        text = ""
        for turn in history:
            role = turn['speaker']
            content = turn['text']
            text += f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>"
        return text

    def _tokenize(self, samples):
        # samples: List of (input_str, target_str)
        full_texts = [s[0] + s[1] for s in samples]
        
        enc = self.tokenizer(
            full_texts, 
            padding=True, 
            truncation=True, 
            max_length=self.config.max_seq_len, 
            return_tensors="pt"
        )
        
        input_ids = enc['input_ids'].to(self.config.device)
        attention_mask = enc['attention_mask'].to(self.config.device)
        labels = input_ids.clone()


        for i, (inp_s, _) in enumerate(samples):
            inp_len = len(self.tokenizer(inp_s)['input_ids'])

            labels[i, :inp_len] = -100
            
        # Mask padding
        labels[attention_mask == 0] = -100
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }

    def get_task_batch(self):

        if not self.domains:
            raise ValueError("No domains loaded!")
            
        domain = random.choice(self.domains)
        samples = self.data_cache[domain]

        selected_samples = random.sample(samples, self.config.k_shot + self.config.q_query)
        
        support_samples = selected_samples[:self.config.k_shot]
        query_samples = selected_samples[self.config.k_shot:]
        
        return self.tokenize_batch(support_samples), self.tokenize_batch(query_samples)
