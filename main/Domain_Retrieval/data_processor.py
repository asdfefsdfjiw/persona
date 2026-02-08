import os
import json
import torch
import numpy as np
import glob
import sys
import traceback
from collections import defaultdict
from sentence_transformers import SentenceTransformer 

# Ensure local imports work regardless of CWD
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

try:
    from config import Config
    from domain_descriptions import DOMAIN_DESCRIPTIONS
except ImportError:
    # Fallback if run from root
    try:
        from Domain_Retrieval.config import Config
        from Domain_Retrieval.domain_descriptions import DOMAIN_DESCRIPTIONS
    except ImportError:
        # Last resort: assume we are in root and folders are in path
        sys.path.append(os.path.join(os.getcwd(), 'Domain_Retrieval'))
        from config import Config
        from domain_descriptions import DOMAIN_DESCRIPTIONS

def load_json(path):
    if not os.path.exists(path):
        # print(f"DEBUG: File not found: {path}")
        return None
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading {path}: {e}")
        return None

def normalize_distribution(dist_dict, key_vocab=None):
    """Convert a dictionary of counts to a normalized probability vector."""
    if not dist_dict:
        return np.zeros(len(key_vocab)) if key_vocab else np.array([])
    
    def get_val(v):
        try:
            return float(v)
        except (ValueError, TypeError):
            return 0.0

    if key_vocab:
        vec = np.zeros(len(key_vocab))
        # Sum all numeric values to get total count
        total = sum(get_val(v) for v in dist_dict.values())
        if total == 0: return vec
        
        for k, v in dist_dict.items():
            if k in key_vocab:
                vec[key_vocab[k]] = get_val(v)
        return vec / total
    else:
        vals = np.array([get_val(v) for v in dist_dict.values()])
        total = vals.sum()
        return vals / total if total > 0 else vals

class DataProcessor:
    def __init__(self):
        self.domains = []
        self.vocabs = {
            "entity": {},
            "intent": {},
            "question_type": {} 
        }
        
        # --- Config for Composite Style Vector ---
        self.personalization_keys = [
            "new_entities", "context_relevance", "history_metadata_usage", 
            "subject_change", "structure_change", "sentiment_style_change", 
            "hedging_change", "interactivity"
        ]
        self.stats_keys = [
            "avg_tokens_per_turn_all", "avg_tokens_per_turn_user", 
            "rare_word_ratio", "subjective_ratio", "relation_entropy",
            "topic_entropy" 
        ]
        self.ttr_keys = ["short", "medium", "long", "extra_long"]
        
        print(f"Loading SBERT model: {Config.SBERT_MODEL_NAME}...")
        self.sbert = SentenceTransformer(Config.SBERT_MODEL_NAME)
    
    def get_topic_embedding(self, domain_name):
        description = DOMAIN_DESCRIPTIONS.get(domain_name, domain_name)
        with torch.no_grad():
            emb = self.sbert.encode(description, convert_to_tensor=True, device='cpu')
        return emb.float()

    def _extract_counts(self, data, keys_to_try):
        if not isinstance(data, dict):
            return {}
        for k in keys_to_try:
            if k in data and isinstance(data[k], dict):
                return data[k]
        
        # Fallback heuristic
        numeric_count = 0
        for v in data.values():
            try:
                float(v)
                numeric_count += 1
            except: pass
        if len(data) > 0 and numeric_count > len(data) / 2:
            return data
        return {}
        
    def _extract_scalars(self, data, keys):
        """Safely extract scalar values from flat dict."""
        vec = []
        if not isinstance(data, dict):
            return [0.0] * len(keys)
        
        for k in keys:
            val = data.get(k, 0.0)
            try:
                vec.append(float(val))
            except:
                vec.append(0.0)
        return vec

    def build_vocabs(self):
        print("Building vocabularies...")
        
        # 1. Entity
        entity_files = glob.glob(os.path.join(Config.ENTITY_DIR, "*_entity_analysis.json"))
        entity_types = set()
        for f in entity_files:
            data = load_json(f)
            counts = self._extract_counts(data, ["entity_counts"])
            entity_types.update(counts.keys())
        self.vocabs["entity"] = {k: i for i, k in enumerate(sorted(list(entity_types)))}
        
        # 2. Intent
        intent_files = glob.glob(os.path.join(Config.INTENT_DIR, "*_intent_analysis.json"))
        intent_types = set()
        for f in intent_files:
            data = load_json(f)
            counts = self._extract_counts(data, ["intent_counts"])
            intent_types.update(counts.keys())
        self.vocabs["intent"] = {k: i for i, k in enumerate(sorted(list(intent_types)))}
        
        # 3. Question Type (Style Part 1)
        style_files = glob.glob(os.path.join(Config.STYLE_DIR, "*_question_style_analysis.json"))
        q_types = set()
        for f in style_files:
            data = load_json(f)
            counts = self._extract_counts(data, ["question_type_counts", "style_counts"])
            q_types.update(counts.keys())
        self.vocabs["question_type"] = {k: i for i, k in enumerate(sorted(list(q_types)))}
        
        print(f"Vocab sizes - Entity: {len(self.vocabs['entity'])}, Intent: {len(self.vocabs['intent'])}, QType: {len(self.vocabs['question_type'])}")

    def get_complex_style_vector(self, domain_name, style_data_raw, personalization_data_raw, stats_data_raw):
        # 1. Question Type Dist (Added question_type_distribution)
        q_counts = self._extract_counts(style_data_raw, ["question_type_distribution", "question_type_counts", "style_counts"])
        q_vec = normalize_distribution(q_counts, self.vocabs["question_type"])
        
        # 2. Personalization
        pers_scores = {}
        if isinstance(personalization_data_raw, dict):
             pers_scores = personalization_data_raw.get("personalization_scores", {})
        p_vec = np.array(self._extract_scalars(pers_scores, self.personalization_keys))
        
        # 3. Stats
        ling_feat = {}
        topic_feat = {}
        if isinstance(stats_data_raw, dict):
             # Some files might have features at top level or nested
            if "linguistic_features" in stats_data_raw:
                ling_feat = stats_data_raw["linguistic_features"]
            else:
                ling_feat = stats_data_raw
                
            if "topic_features" in stats_data_raw:
                topic_feat = stats_data_raw["topic_features"]
            else:
                topic_feat = stats_data_raw
        
        combined_stats = {**ling_feat, **topic_feat}
        s_vec_main = np.array(self._extract_scalars(combined_stats, self.stats_keys))
        
        ttr_dict = ling_feat.get("bucket_ttr", {})
        s_vec_ttr = np.array(self._extract_scalars(ttr_dict, self.ttr_keys))
        
        full_style_vec = np.concatenate([q_vec, p_vec, s_vec_main, s_vec_ttr])
        return full_style_vec

    def vectorize_features(self, ent_data, int_data, sty_data, pers_data, stats_data):
        """
        New method to convert raw dictionary data (from memory or file) into feature tensors.
        """
        # --- Entity Features ---
        ent_dict = self._extract_counts(ent_data, ["entity_distribution", "entity_counts"])
        ent_dist_vec = normalize_distribution(ent_dict, self.vocabs["entity"])
        ent_density = float(ent_data.get("entity_density_per_100_tokens", 0.0)) if isinstance(ent_data, dict) else 0.0
        ent_vec = np.concatenate([[ent_density], ent_dist_vec])
        
        # --- Intent Features ---
        int_dict = self._extract_counts(int_data, ["intent_distribution", "intent_counts"])
        int_vec = normalize_distribution(int_dict, self.vocabs["intent"])
        
        # --- Style Features ---
        # Note: We pass domain_name="" as it's not strictly needed for calculation logic anymore
        sty_vec = self.get_complex_style_vector("", sty_data, pers_data, stats_data)
        
        return torch.tensor(ent_vec, dtype=torch.float32), \
               torch.tensor(int_vec, dtype=torch.float32), \
               torch.tensor(sty_vec, dtype=torch.float32)

    def get_single_domain_features(self, domain_name):
        def safe_load(path):
            d = load_json(path)
            return d if d is not None else {}
            
        ent_data = safe_load(os.path.join(Config.ENTITY_DIR, f"{domain_name}_entity_analysis.json"))
        int_data = safe_load(os.path.join(Config.INTENT_DIR, f"{domain_name}_intent_analysis.json"))
        sty_data = safe_load(os.path.join(Config.STYLE_DIR, f"{domain_name}_question_style_analysis.json"))
        pers_data = safe_load(os.path.join(Config.PERSONALIZATION_DIR, f"{domain_name}_personalization_analysis.json"))
        stats_data = safe_load(os.path.join(Config.STATS_DIR, f"{domain_name}_stats_features.json"))
        
        return self.vectorize_features(ent_data, int_data, sty_data, pers_data, stats_data)

    def process_all_domains(self):
        print("Starting processing...")
        if not self.vocabs["entity"]:
            self.build_vocabs()
            
        files = glob.glob(os.path.join(Config.ENTITY_DIR, "*_entity_analysis.json"))
        all_domains = sorted([os.path.basename(f).replace("_entity_analysis.json", "") for f in files])
        train_domains = [d for d in all_domains if d not in Config.TARGET_DOMAINS]
        
        print(f"Found {len(all_domains)} total. Processing {len(train_domains)} source domains.")
        
        processed_data = []
        for dom in train_domains:
            topic_vec = self.get_topic_embedding(dom)
            ent_vec, int_vec, sty_vec = self.get_single_domain_features(dom)
            
            # Confidence
            count = 10
            try:
                d = load_json(os.path.join(Config.ENTITY_DIR, f"{dom}_entity_analysis.json"))
                if d: count = d.get("total_texts_analyzed", 10)
            except: pass

            processed_data.append({
                "name": dom,
                "topic": topic_vec, 
                "entity": ent_vec,
                "intent": int_vec,
                "style": sty_vec,
                "count": count
            })
            
        print(f"Processed {len(processed_data)} domains.")
        if processed_data:
            Config.FEAT_DIMS["entity"] = processed_data[0]["entity"].shape[0]
            Config.FEAT_DIMS["intent"] = processed_data[0]["intent"].shape[0]
            Config.FEAT_DIMS["style"] = processed_data[0]["style"].shape[0]
            print(f"Computed Dimensions: {Config.FEAT_DIMS}")
            
        torch.save(processed_data, Config.PROCESSED_DATA_PATH)
        print(f"Saved to {Config.PROCESSED_DATA_PATH}")

if __name__ == "__main__":
    try:
        dp = DataProcessor()
        dp.process_all_domains()
    except Exception:
        traceback.print_exc()
