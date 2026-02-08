import torch
import torch.nn.functional as F
import numpy as np
import os
import json
import ast
from sentence_transformers import SentenceTransformer
from config import Config
from model import MultiViewGraphRetriever
from data_processor import DataProcessor
from domain_descriptions import DOMAIN_DESCRIPTIONS
from train import compute_confidence

try:
    from online_analyzer import OnlineFewShotAnalyzer
    ANALYZER_AVAILABLE = True
except ImportError:
    print("Warning: Online Analyzer not found. Real few-shot analysis disabled.")
    ANALYZER_AVAILABLE = False

class ExperimentRunner:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using Device: {self.device}")
        
        # Initialize Online Analyzer if available
        self.analyzer = None
        if ANALYZER_AVAILABLE:
            model_path = "/home/ma-user/work/meta-llama/Meta-Llama-3-8B-Instruct"
            if os.path.exists(model_path):
                 self.analyzer = OnlineFewShotAnalyzer(model_path=model_path)
            else:
                 self.analyzer = OnlineFewShotAnalyzer()

        self.retriever = None
        
        # Load Data first to get dimensions
        self.train_data_path = os.path.join(Config.MODEL_SAVE_PATH, "train_domain_data.pt")
        if os.path.exists(self.train_data_path):
            self.train_data = torch.load(self.train_data_path)
            if len(self.train_data) > 0:
                Config.FEAT_DIMS["entity"] = self.train_data[0]["entity"].shape[0]
                Config.FEAT_DIMS["intent"] = self.train_data[0]["intent"].shape[0]
                Config.FEAT_DIMS["style"] = self.train_data[0]["style"].shape[0]
                print(f"Updated Features Dims for Inference: {Config.FEAT_DIMS}")
        else:
             print("Warning: Train data not found at", self.train_data_path)
             self.train_data = []

        self.retriever = self.load_retriever()
        
        # Helper: Pre-compute training graph components needed for "Insertion"
        # Only if train data exists
        if len(self.train_data) > 0:
            print(f"Pre-loading {len(self.train_data)} training domains for retrieval...")
            self.t_topic = torch.stack([d["topic"] for d in self.train_data]).to(self.device).float()
            self.t_entity = torch.stack([d["entity"] for d in self.train_data]).to(self.device).float()
            self.t_intent = torch.stack([d["intent"] for d in self.train_data]).to(self.device).float()
            self.t_style = torch.stack([d["style"] for d in self.train_data]).to(self.device).float()
            self.t_counts = torch.tensor([d["count"] for d in self.train_data]).to(self.device).float()
        else:
            print("Warning: No training data loaded. Retrieval will fail.")
        
        # Load Real SBERT
        print(f"Loading SBERT for inference: {Config.SBERT_MODEL_NAME}")
        self.sbert = SentenceTransformer(Config.SBERT_MODEL_NAME)
        
        # Load Source Domain 256-dim Embeddings
        self.source_embedding_path = Config.SOURCE_EMBEDDING_PATH
        self.source_soft_tokens = self.load_source_soft_tokens()
        
        # Load Vocabs (Re-use DataProcessor logic for alignment)
        self.dp = DataProcessor()
        self.dp.build_vocabs() 
        self.vocabs = self.dp.vocabs

    def load_retriever(self):
        model = MultiViewGraphRetriever(feat_dims=Config.FEAT_DIMS).to(self.device)
        model_path = os.path.join(Config.MODEL_SAVE_PATH, "graph_retriever.pth")
        if not os.path.exists(model_path):
             print(f"Warning: Retriever model not found at {model_path}! Using random init.")
        else:
            try:
                model.load_state_dict(torch.load(model_path, map_location=self.device))
                model.eval()
            except RuntimeError as e:
                print(f"Error loading model weights: {e}. Check if dimensions match.")
        return model

    def load_source_soft_tokens(self):
        if os.path.exists(self.source_embedding_path):
            print(f"Loading source embeddings (256-dim) from {self.source_embedding_path}")
            try:
                data = torch.load(self.source_embedding_path, map_location=self.device)
                if not isinstance(data, dict):
                    print("Warning: embedding file is not a dict.")
                    return {}
                
                # Check for Structure specified by User: {'domain_names': "['A',...]", 'embeddings': Tensor}
                if 'domain_names' in data and 'embeddings' in data:
                    print("  Detected User Structure: 'domain_names' and 'embeddings'")
                    names_raw = data['domain_names']
                    vecs = data['embeddings']
                    
                    # Parse names if string
                    names = []
                    if isinstance(names_raw, str):
                        try:
                            names = ast.literal_eval(names_raw)
                        except:
                            print(f"  Error parsing domain_names string: {names_raw[:50]}...")
                            return {}
                    elif isinstance(names_raw, list):
                        names = names_raw
                        
                    if len(names) == len(vecs):
                        print(f"  Successfully loaded {len(names)} soft tokens.")
                        return {n: v for n, v in zip(names, vecs)}
                    else:
                        print(f"  Mismatch: {len(names)} names vs {len(vecs)} embeddings.")
                        return {}

                # Check for Structure 1: {'names': [...], 'embeddings': Tensor}
                keys = list(data.keys())
                list_key = None
                tensor_key = None
                
                for k, v in data.items():
                    if isinstance(v, list) and len(v) > 0 and isinstance(v[0], str):
                        list_key = k
                    if isinstance(v, torch.Tensor) and v.dim() == 2:
                        tensor_key = k
                        
                if list_key and tensor_key:
                    print(f"  Detected Separated Format: names='{list_key}', vecs='{tensor_key}'")
                    names = data[list_key]
                    vecs = data[tensor_key]
                    if len(names) == len(vecs):
                        return {n: v for n, v in zip(names, vecs)}
                
                # Fallback to standard dict
                return data
            except Exception as e:
                print(f"Error loading soft tokens: {e}")
                return {}
        else:
            print("Warning: Source embedding file not found. Fusion step will be skipped (Just retrieval).")
            return {}

    def get_text_embedding(self, text):
        """
        Use Real SBERT embedding.
        """
        if self.sbert is not None:
             with torch.no_grad():
                 return self.sbert.encode(text, convert_to_tensor=True, device='cpu').float()
        else:
            # Fallback only if SBERT failed to load
            print("Warning: Using Hash Embedding (SBERT Missing)!")
            seed = sum([ord(c) for c in text[:50]]) 
            rng = np.random.RandomState(seed)
            return torch.tensor(rng.randn(Config.FEAT_DIMS["topic"]), dtype=torch.float32)

    def extract_features_from_raw_jsonl(self, domain_name, num_samples=0):
        """
        Reads raw jsonl for a target domain and extracts features on the fly.
        num_samples: 0 for Zero-shot, >0 for Few-shot
        """
        file_path = os.path.join(Config.RAW_DATA_DIR, f"{domain_name}.jsonl")
        
        lines = []
        if os.path.exists(file_path):
            with open(file_path, 'r', encoding='utf-8') as f:
                for i, line in enumerate(f):
                    if num_samples > 0 and i >= num_samples:
                        break
                    json_line = json.loads(line)
                    lines.append(json_line)
                    if num_samples == 0: break # Just need one for zero-shot query
        else:
            print(f"Warning: {file_path} not found. using Mock Data.")
        
        # --- Feature Synthesis ---
        
        # 1. Topic Feature
        if num_samples == 0:
            # Zero-shot: Topic is derived from User's specific Question
            if lines:
                # Assuming standard format has "question" or "input"
                # Adjust key based on your actual data format
                user_msg = lines[0].get("question", "") or lines[0].get("input", "") or str(lines[0])
                topic_text = user_msg
            else:
                # Fallback: Domain Name
                topic_text = domain_name
            
            # Confidence is 0 for stats
            count = 0
            ent_vec = torch.zeros(Config.FEAT_DIMS["entity"])
            int_vec = torch.zeros(Config.FEAT_DIMS["intent"])
            sty_vec = torch.zeros(Config.FEAT_DIMS["style"])
            
        else:
            # Few-shot: Topic is derived from Domain Description (General knowledge)
            from domain_descriptions import DOMAIN_DESCRIPTIONS
            topic_text = DOMAIN_DESCRIPTIONS.get(domain_name, domain_name)
            
            count = num_samples
            
            # --- REAL ONLINE ANALYSIS ---
            if self.analyzer:
                print(f"  [Online Analysis] Analyzing {num_samples} real samples for {domain_name}...")
                ent_d, int_d, sty_d, pers_d, stat_d = self.analyzer.analyze_samples(lines)
                # Convert raw stats to vectors
                ent_vec, int_vec, sty_vec = self.dp.vectorize_features(ent_d, int_d, sty_d, pers_d, stat_d)
            else:
                # Fallback: Load Pre-computed Analysis Data (Legacy Mode)
                print(f"  [Offline Analysis] Loading pre-computed files for {domain_name}...")
                ent_vec, int_vec, sty_vec = self.dp.get_single_domain_features(domain_name)

        # Get Embedding (Simulates SBERT)
        topic_vec = self.get_text_embedding(topic_text)

        # Return dict with debug info
        return {
            "name": domain_name,
            "topic": topic_vec,
            "topic_sample": topic_text, # Added for debug printing
            "entity": ent_vec,
            "intent": int_vec,
            "style": sty_vec,
            "count": count
        }

    def run_retrieval_and_fusion(self, domain_name, k=3, shot_setting=0):
        print(f"\n{'='*50}")
        print(f"Processing Target Domain: {domain_name} | Setting: {shot_setting}-shot")
        print(f"{'='*50}")
        
        # 1. Extract Features (Real Online Analysis)
        target_feat = self.extract_features_from_raw_jsonl(domain_name, num_samples=shot_setting)
        
        # 2. Run Retrieval (Algorithm: Cosine Sim of Content Embeddings)
        results = self.find_similar_domains(target_feat, top_k=k)
        
        print("\n[Retrieval Results]")
        for rank, (r_name, r_score) in enumerate(results):
            print(f"  Rank {rank+1}: {r_name} (Score: {r_score:.4f})")
        
        # 3. Fuse Soft Tokens
        if not self.source_soft_tokens:
            print("  Warning: No source soft tokens loaded. Skipping fusion.")
            return None
            
        # Get embeddings
        neighbor_names = [r[0] for r in results]
        scores = torch.tensor([r[1] for r in results]).to(self.device)
        
        # Softmax weights
        weights = F.softmax(scores, dim=0) # Temperature=1.0
        
        # Get first val for shape
        first_key = list(self.source_soft_tokens.keys())[0]
        first_val = self.source_soft_tokens[first_key]
        if isinstance(first_val, dict): 
            first_val = first_val.get('embedding', first_val.get('vector', list(first_val.values())))
        if isinstance(first_val, list): first_val = torch.tensor(first_val)
        
        fused_embedding = torch.zeros_like(first_val).to(self.device).float()
        
        print("\n[Fusion weights]")
        valid_fusion = False
        for name, w in zip(neighbor_names, weights):
            print(f"  {name}: {w:.4f}")
            if name in self.source_soft_tokens:
                token = self.source_soft_tokens[name]
                if isinstance(token, dict):
                    token = token.get('embedding', token.get('vector', list(token.values())))
                if isinstance(token, list):
                    token = torch.tensor(token)
                
                fused_embedding += w * token.to(self.device).float()
                valid_fusion = True
            else:
                print(f"  Warning: No token for {name}")
                
        if valid_fusion:
            return fused_embedding
        else:
            return None

    def find_similar_domains(self, target_feat, top_k=3):
        """
        Computes similarity between target features and all source domains.
        Uses the trained GNN model (as a content projector).
        """
        # 1. Prepare Target Tensors
        q_topic = target_feat["topic"].to(self.device).view(1, -1)
        q_entity = target_feat["entity"].to(self.device).view(1, -1)
        q_intent = target_feat["intent"].to(self.device).view(1, -1)
        q_style = target_feat["style"].to(self.device).view(1, -1)
        
        # 2. Compute Query Embedding (Inductive: Identity Adjacency)
        # We treat query as isolated node
        adj_identity = torch.eye(1).to(self.device)
        
        with torch.no_grad():
             # Note: We pass None for confidences, assuming mean fusion or handling in model
             z_query, _ = self.retriever(q_topic, q_entity, q_intent, q_style, adj_identity)
        
        # 3. Compute/Get Source Embeddings
        if not hasattr(self, 'z_source'):
            self.compute_source_embeddings()
            
        # 4. Cosine Similarity
        z_query_norm = F.normalize(z_query, p=2, dim=1)
        z_source_norm = F.normalize(self.z_source, p=2, dim=1)
        
        scores = torch.mm(z_query_norm, z_source_norm.t()).squeeze(0) # (N,)
        
        # 5. Rank
        top_k_indices = torch.topk(scores, k=min(top_k, len(scores))).indices
        results = []
        for idx in top_k_indices.cpu().numpy():
            name = self.train_data[idx]["name"]
            score = scores[idx].item()
            results.append((name, score))
            
        return results

    def compute_source_embeddings(self):
         """
         Pre-computes embeddings for all source domains using the same model.
         Uses Identity Adjacency for fair content-based comparison with isolated query.
         """
         if not hasattr(self, 't_topic'):
             raise ValueError("Training data not loaded. Cannot index sources.")
             
         N = self.t_topic.shape[0]
         adj = torch.eye(N).to(self.device)
         
         with torch.no_grad():
             self.z_source, _ = self.retriever(
                 self.t_topic, self.t_entity, self.t_intent, self.t_style, adj
             )
         print(f"Indexed {N} source domains.")

    def run_full_experiment(self):
        results_dir = os.path.join(Config.BASE_DIR, "experiment_results")
        os.makedirs(results_dir, exist_ok=True)
        
        results_log = {}
        
        # Determine targets
        targets = getattr(Config, 'TARGET_DOMAINS', ["Politics", "Economics", "Psychology"])
        
        for shot in [0, 5]: # Zero-shot and 5-shot
            print(f"\n--- Running {shot}-shot Experiment ---")
            shot_results = {}
            for target in targets:
                # Run retrieval and fusion
                fused_token = self.run_retrieval_and_fusion(target, k=3, shot_setting=shot)
                
                if fused_token is not None:
                    # Save the fused token 
                    save_name = f"{target}_{shot}shot_fused.pt"
                    save_path = os.path.join(results_dir, save_name)
                    torch.save(fused_token, save_path)
                    print(f"Saved fused token to {save_path}")
                    shot_results[target] = "Success"
                else:
                    shot_results[target] = "Failed (No source tokens)"
            
            results_log[f"{shot}-shot"] = shot_results
            
        print("\nExperiment Preparation Complete.")
        print(json.dumps(results_log, indent=2))

if __name__ == "__main__":
    runner = ExperimentRunner()
    # Uncomment to run full batch experiment
    # runner.run_full_experiment()
    
    # Or run a single test for verification
    runner.run_retrieval_and_fusion("Politics", k=3, shot_setting=5)
