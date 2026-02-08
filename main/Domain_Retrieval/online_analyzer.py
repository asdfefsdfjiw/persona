import torch
import torch.nn.functional as F
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
import json
import re
from collections import Counter
from tqdm import tqdm
from scipy.stats import entropy
import nltk
from config import Config

try:
    from torch_npu.contrib import transfer_to_npu
    torch.npu.set_compile_mode(jit_compile=False) 
    print("★ NPU Optimization Enabled")
except ImportError:
    pass

# ================= PROMPTS =================

PROMPTS = {
    "entity": """Identify entities in the text and classify them into: activity, product, concept, field_of_study, creative_work, person, lifestyle, media_content, skill, organization, location, event, technology, social_issue, other.
Text: "{text}"
Output JSON: {{"entities": [{{"name": "X", "type": "product"}}]}}""",

    "intent": """Classify intent into ONE: Information_Seeking, How_To_Instruction, Troubleshooting, Recommendation, Comparison, Explanation, Planning, Creative_Assistance, Opinion_Feedback, Learning_Education, Social_ChitChat, Analysis_Evaluation, Location_Navigation, Motivation_Support, Other.
User Query: "{text}"
Output JSON: {{"intent": "Category_Name"}}""",

    "style": """Classify question style into ONE: What_Question, How_Question, Why_Question, YesNo_Question, Polite_Request, Context_First_Query, Statement_As_Query, Confirmation_Check, Alternative_Choice, Other.
User Input: "{text}"
Output JSON: {{"type": "Category_Name"}}"""
}

# ================= ANALYZER =================

class OnlineFewShotAnalyzer:
    def __init__(self, model_path="meta-llama/Meta-Llama-3-8B-Instruct"):
        self.device = torch.device("npu:0" if "npu" in str(torch.device("cuda" if torch.cuda.is_available() else "cpu")) else "cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading Analysis LLM from {model_path} on {self.device}...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, 
            torch_dtype=torch.float32,
            trust_remote_code=True
        ).to(self.device)
        self.model.eval()
        
        # Download NLTK resources quietly
        try: nltk.data.find('corpora/stopwords') 
        except LookupError: nltk.download('stopwords', quiet=True)
        try: nltk.data.find('sentiment/vader_lexicon.zip')
        except LookupError: nltk.download('vader_lexicon', quiet=True)

    def _batch_generate(self, prompts, max_new_tokens=256):
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=0.1,
                pad_token_id=self.tokenizer.eos_token_id, use_cache=True
            )
        input_len = inputs.input_ids.shape[1]
        return self.tokenizer.batch_decode(outputs[:, input_len:], skip_special_tokens=True)

    def _parse_json(self, text, key):
        try:
            s = text[text.find('{'):text.rfind('}')+1]
            d = json.loads(s)
            return d.get(key)
        except: return None

    def analyze_samples(self, samples):
        """
        Analyze a list of sample dicts (few-shot data).
        Returns aggregated raw stats that match valid file format for DataProcessor.
        samples: list of dicts, e.g. [{"question": "...", "response": "..."}]
        """
        texts = [s.get("question", s.get("input", "")) for s in samples]
        texts = [t[:500] for t in texts if t.strip()] # Truncate and filter
        
        if not texts: return {}, {}, {}, {}, {}

        print(f"  Analyzing {len(texts)} samples with LLM...")
        
        # 1. Entity Analysis
        print("  - Extracting Entities...")
        ent_prompts = [PROMPTS["entity"].format(text=t) for t in texts]
        ent_outs = self._batch_generate(ent_prompts)
        ent_counts = Counter()
        total_ents = 0
        for out in ent_outs:
            ents = self._parse_json(out, "entities")
            if ents:
                for e in ents:
                    ent_counts[e.get("type", "other")] += 1
                    total_ents += 1
        
        # 2. Intent Analysis
        print("  - Classifying Intents...")
        int_prompts = [PROMPTS["intent"].format(text=t) for t in texts]
        int_outs = self._batch_generate(int_prompts, max_new_tokens=32)
        int_counts = Counter()
        for out in int_outs:
            val = self._parse_json(out, "intent")
            if val: int_counts[val] += 1

        # 3. Question Style Analysis
        print("  - Classifying Style...")
        sty_prompts = [PROMPTS["style"].format(text=t) for t in texts]
        sty_outs = self._batch_generate(sty_prompts, max_new_tokens=32)
        sty_counts = Counter()
        for out in sty_outs:
            val = self._parse_json(out, "type")
            if val: sty_counts[val] += 1
            
        # 4. CPU Stats (Lightweight version)
        print("  - Computing Linguistic Stats...")
        all_tokens = []
        for t in texts:
            all_tokens.extend(re.findall(r'\w+', t.lower()))
        
        avg_len = len(all_tokens) / len(texts) if texts else 0
        ttr = len(set(all_tokens)) / len(all_tokens) if all_tokens else 0
        
        # Stopword filtering for entropy
        stops = set(nltk.corpus.stopwords.words('english'))
        content_tokens = [w for w in all_tokens if w not in stops]
        c_counts = Counter(content_tokens)
        probs = [c/len(content_tokens) for c in c_counts.values()]
        topic_ent = entropy(probs) if probs else 0.0

        # --- Construct DataProcessor-compatible Dicts ---
        
        # Entity Data
        ent_data = {
            "entity_counts": dict(ent_counts),
            "entity_density_per_100_tokens": (total_ents / len(all_tokens) * 100) if all_tokens else 0
        }
        
        # Intent Data
        int_data = {"intent_counts": dict(int_counts)}
        
        # Style Data (QType)
        sty_data = {"question_type_counts": dict(sty_counts)}
        
        # Stats Data
        stats_data = {
            "linguistic_features": {
                "avg_tokens_per_turn_user": avg_len,
                "rare_word_ratio": 0.1, # Dummy for speed
                "bucket_ttr": {"short": ttr, "medium": ttr, "long": ttr, "extra_long": ttr} 
            },
            "topic_features": {"topic_entropy": topic_ent}
        }
        
        # Personalization (Skip for cold start)
        pers_data = {"personalization_scores": {k:0 for k in ["new_entities","context_relevance","history_metadata_usage","subject_change","structure_change","sentiment_style_change","hedging_change","interactivity"]}}

        return ent_data, int_data, sty_data, pers_data, stats_data
