import sys
import os
import torch
import json
import logging
import numpy as np
import collections
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import r2_score
from scipy.stats import pearsonr

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Evaluation.config import EvalConfig
from Evaluation.utils import EmbeddingLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Explainability")

def flatten_features(feat_dict, prefix=""):
    """Flatten nested stats dictionary into a single feature vector"""
    items = {}
    for k, v in feat_dict.items():
        if isinstance(v, dict):
            items.update(flatten_features(v, f"{prefix}{k}."))
        elif isinstance(v, list):
            # Skip list features like keywords for regression
            pass 
        elif isinstance(v, (int, float)):
            items[f"{prefix}{k}"] = v
    return items

def load_stats_features():
    """Load Ground Truth Stats features for all domains"""
    stats_dir = os.path.join(EvalConfig.PROJECT_ROOT, "Soft-token", "Graph", "stats")
    
    domain_feats = {}
    feature_names = []

    all_domains = EvalConfig.SOURCE_DOMAINS + EvalConfig.TARGET_DOMAINS + EvalConfig.OTHER_DOMAINS
    
    for domain in all_domains:
        path = os.path.join(stats_dir, f"{domain}_stats_features.json")
        if not os.path.exists(path):
            logger.warning(f"Stats file not found for: {domain}")
            continue
            
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        # Flatten
        feats = flatten_features(data)
        domain_feats[domain] = feats
        if not feature_names:
            feature_names = list(feats.keys())
            
    logger.info(f"Loaded stats for {len(domain_feats)} domains. Feature count: {len(feature_names)}")
    return domain_feats, feature_names

def run_probing_task():
    print("="*60)
    print("Running Meta-LoRA Soft-Token Explainability Probe")
    print("Hypothesis: Soft-token embeddings linearly encode interpretable domain statistics.")
    print("="*60)
    

    logger.info("Loading Soft-token Embeddings...")
    embeddings = EmbeddingLoader.load_domain_embeddings()
    if isinstance(embeddings, torch.Tensor):
        # Need mapping if tensor
        all_domains = EvalConfig.SOURCE_DOMAINS + EvalConfig.TARGET_DOMAINS + EvalConfig.OTHER_DOMAINS
        vectors = embeddings.numpy()
        embed_dict = {d: vectors[i] for i, d in enumerate(all_domains) if i < len(vectors)}
    else:
        embed_dict = {k: v.numpy() for k,v in embeddings.items()}

    domain_feats, feature_names = load_stats_features()
    
    # Align Data
    common_domains = sorted(list(set(embed_dict.keys()) & set(domain_feats.keys())))
    logger.info(f"Aligned {len(common_domains)} domains for analysis.")
    
    if len(common_domains) < 5:
        logger.error("Too few domains to run regression probe.")
        return

    X = np.stack([embed_dict[d] for d in common_domains])
 
    results = {}
    
    print(f"\nProbing {len(feature_names)} features (Leave-One-Out Cross Validation)...")
    print("-" * 60)
    print(f"{'Feature Name':<40} | {'R² Score':<10} | {'Pearson r':<10}")
    print("-" * 60)
    
    high_confidence_counts = 0
    
    for feat in feature_names:
        Y = np.array([domain_feats[d][feat] for d in common_domains])
        
        # Normalize Y
        if Y.std() == 0:
            continue
        Y = (Y - Y.mean()) / Y.std()
        
        # Simple Linear Probe
        # Since N_samples (25) < N_features (256), use Ridge or reduce dim
        # But we want to see if *any* linear combination predicts Y.
        # Leave-One-Out CV
        loo = LeaveOneOut()
        y_true, y_pred = [], []
        
        for train_ix, test_ix in loo.split(X):
            X_train, X_test = X[train_ix], X[test_ix]
            Y_train, Y_test = Y[train_ix], Y[test_ix]
            
            model = Ridge(alpha=1.0)
            model.fit(X_train, Y_train)
            pred = model.predict(X_test)
            
            y_true.append(Y_test[0])
            y_pred.append(pred[0])
            
        r2 = r2_score(y_true, y_pred)
        pearson, _ = pearsonr(y_true, y_pred)
        
        results[feat] = r2
        
        # Print significant ones
        if r2 > 0.0: # threshold for display
            print(f"{feat:<40} | {r2:.4f}     | {pearson:.4f}")
        
        if r2 > 0.5:
             high_confidence_counts += 1

    print("-" * 60)
    print(f"Summary: {high_confidence_counts} features solvable with R² > 0.5")
    
    report_path = "results/meta_lora/explainability_report.json"
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, 'w') as f:
        json.dump(results, f, indent=2)
        
    print(f"Detailed probing results saved to {report_path}")
    
    if high_confidence_counts > 5:
        print("\n✅ Success: Soft-token space has detailed linear correspondence to linguistic features.")
        print("   This validates that the GNN module effectively compressed understandable semantics.")
    else:
        print("\n⚠️ Note: Low linear correspondence suggesting Soft-token encodes non-linear/abstract features.")

if __name__ == "__main__":
    run_probing_task()
