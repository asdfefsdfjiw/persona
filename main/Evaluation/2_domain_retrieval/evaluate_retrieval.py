import sys
import os
import torch
import logging
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Evaluation.config import EvalConfig
from Evaluation.utils import EmbeddingLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("RetrievalEval")

def predict_topk(target_vectors, source_vectors, source_names, k=3):
    
    sim_matrix = cosine_similarity(target_vectors, source_vectors)
    preds = []
    scores = []
    
    for i in range(len(target_vectors)):
        indices = np.argsort(sim_matrix[i])[::-1][:k]
        preds.append([source_names[idx] for idx in indices])
        scores.append([sim_matrix[i][idx] for idx in indices])
        
    return preds, scores

def evaluate_retrieval():
    logger.info("Loading Embeddings...")
    embeddings = EmbeddingLoader.load_domain_embeddings()
    if not isinstance(embeddings, dict):
        
        vectors = embeddings.numpy()
        labels = EvalConfig.SOURCE_DOMAINS + EvalConfig.TARGET_DOMAINS + EvalConfig.OTHER_DOMAINS
        if len(vectors) != len(labels):
            logger.error("Embedding count does not match domain list in Config. Cannot map.")
            return
        embed_dict = {l: vectors[i] for i, l in enumerate(labels)}
    else:
        embed_dict = {k: v.numpy() if hasattr(v, 'numpy') else v for k,v in embeddings.items()}

    # Data Setup
    source_names = EvalConfig.SOURCE_DOMAINS
    target_names = EvalConfig.TARGET_DOMAINS
    
    source_vecs = np.stack([embed_dict[n] for n in source_names])
    target_vecs = np.stack([embed_dict[n] for n in target_names])
    
    # Predict
    logger.info(f"Retrieving Top-3 Source Domains for {len(target_names)} Target Domains...")
    preds, scores = predict_topk(target_vecs, source_vecs, source_names, k=3)
    
    print("="*50)
    print("Domain Retrieval Results")
    print("="*50)
    
    for i, target in enumerate(target_names):
        print(f"Target: {target}")
        print(f"  Top-3 Retrieved: {preds[i]}")
        print(f"  Confidences:     {['%.3f'%s for s in scores[i]]}")
        print("-" * 30)

if __name__ == "__main__":
    evaluate_retrieval()
