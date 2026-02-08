#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Find Similar Users Script
Calculates user similarity based on domain preferences using SentenceTransformers.
Optimized for A100.
"""

import json
import os
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Tuple
from tqdm import tqdm
from sentence_transformers import SentenceTransformer



BASE_PATH = Path(__file__).resolve().parent.parent
INPUT_DIR = BASE_PATH / "data" / "domain_preferences"
OUTPUT_DIR = BASE_PATH / "data" / "similar_users"
# Default embedding model path (offline), fallback to HuggingFace if not found
DEFAULT_MODEL_PATH = "/data/all-MiniLM-L6-v2"
MODEL_PATH = os.environ.get("EMBEDDING_MODEL_PATH", DEFAULT_MODEL_PATH)
if not os.path.exists(MODEL_PATH):
    print(f"⚠️ Local model path {MODEL_PATH} not found. Using 'all-MiniLM-L6-v2' from Hub.")
    MODEL_PATH = "sentence-transformers/all-MiniLM-L6-v2"

# Target Domains for Similarity Calculation
TARGET_DOMAINS = [
    "Book", "Social_Media", "Sports", "Cooking_and_Baking", "Self-improvement",
    "Electronics", "Forms_of_Living", "Car", "Movie", "Fashion",
    "Fitness", "Family", "Travel", "Animal", "Game"
]

# Target User Range (0-1249)
USER_IDS = range(1250)

# Similarity Settings
TOP_K = 10           # Find top 10 similar users
SIM_THRESHOLD = 0.7  # Only consider users with similarity > 0.7

# Device Configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def clean_preference_text(text: str) -> str:
    """Removes bullets and extra whitespace to form a clean semantic string."""
    if not text or not isinstance(text, str):
        return ""
    # Filter out potential 'No data' messages if they were generated
    if "No data available" in text:
        return ""
        
    lines = [line.lstrip("•-* ").strip() for line in text.split('\n')]
    valid_lines = [line for line in lines if line]
    return " ".join(valid_lines)

def load_all_user_preferences() -> Dict[int, str]:
    """
    Loads preferences for all users across the 5 target domains.
    Returns: {user_id: "combined_text_of_all_5_domains"}
    """
    user_docs = {uid: [] for uid in USER_IDS}
    
    print(f" Loading preferences from {INPUT_DIR}...")
    
    for domain in TARGET_DOMAINS:
        file_path = INPUT_DIR / f"{domain}_preferences.jsonl"
        if not file_path.exists():
            print(f" Warning: Missing preference file for domain '{domain}'")
            continue
            
        print(f"   - Reading {domain}...")
        count = 0
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    record = json.loads(line)
                    uid = int(record.get("user_id", -1))
                    
                    if uid in user_docs:
                        pref = record.get("preferences", "")
                        clean_pref = clean_preference_text(pref)
                        if clean_pref:
                            # Add domain tags to help the embedding model differentiate context
                            user_docs[uid].append(f"[{domain}] {clean_pref}")
                            count += 1
                except json.JSONDecodeError:
                    continue
        print(f"     -> Loaded {count} records.")

    # Join all domain texts for each user
    final_docs = {}
    for uid, docs in user_docs.items():
        if docs:
            final_docs[uid] = " ".join(docs)
        else:
            final_docs[uid] = "" # Keep empty users to maintain ID alignment if needed, or skip
            
    return final_docs


def main():
    print("=== User Similarity Search (2xV100 Optimized) ===")
    print(f"Target Domains: {TARGET_DOMAINS}")
    print(f"Settings: Top-K={TOP_K}, Threshold={SIM_THRESHOLD}")
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    

    user_texts_map = load_all_user_preferences()
    
    # Sort keys to ensure index alignment (0 to 1249)
    sorted_uids = sorted(list(USER_IDS))
    corpus_sentences = [user_texts_map[uid] for uid in sorted_uids]
    
    # Check for empty corpus
    non_empty = sum(1 for t in corpus_sentences if t)
    print(f"Total Users: {len(sorted_uids)}")
    print(f"   Users with valid preferences: {non_empty}")
    
    if non_empty == 0:
        print("No valid preference data found to process. Exiting.")
        return

    print(f"\nLoading Embedding Model on {DEVICE}...")
    model = SentenceTransformer(MODEL_PATH, device=DEVICE)
    
    print(" Encoding user profiles...")
    # Batch size can be high for simple embeddings on A100
    embeddings = model.encode(
        corpus_sentences, 
        batch_size=128, 
        show_progress_bar=True, 
        convert_to_tensor=True,
        normalize_embeddings=True # Crucial for Cosine Similarity
    )
    
    # (N, D) @ (D, N) -> (N, N)
    # On GPU this is instantaneous for 1250x1250
    cos_scores = torch.mm(embeddings, embeddings.transpose(0, 1))
    
    # Move to CPU for processing to avoid GPU memory fragmentation for logic handling
    # Convert to half precision numpy if memory was an issue, but 1250*1250 float32 is only 6MB.
    cos_scores = cos_scores.cpu().numpy()
    
    # Mask diagonal (similarity to self should be ignored)
    np.fill_diagonal(cos_scores, -1.0)
    
    output_path = OUTPUT_DIR / f"similar_users_top{TOP_K}_thresh{int(SIM_THRESHOLD*100)}.jsonl"
    print(f"Saving results to {output_path}...")
    
    with open(output_path, 'w', encoding='utf-8') as f:
        # Loop over each user (row)
        for idx, uid in enumerate(tqdm(sorted_uids, desc="Writing Results")):
            # Get scores for this user
            user_scores = cos_scores[idx]
            
            # Filter by threshold
            # Returns tuple of arrays (indices,)
            valid_indices = np.where(user_scores >= SIM_THRESHOLD)[0]
            
            if len(valid_indices) == 0:
                out_record = {
                    "user_id": uid,
                    "similar_users": [],
                    "message": "No users found above threshold."
                }
            else:
                # Get the scores for these valid indices
                valid_scores = user_scores[valid_indices]
                
                # Sort: we want highest scores first. argsort sorts ascending, so we take tail and reverse
                # If we have more than Top-K, slice.
                sorted_loc_indices = np.argsort(valid_scores)[::-1] # indices into valid_indices array
                top_loc_indices = sorted_loc_indices[:TOP_K]
                
                # Map back to global user indices
                final_indices = valid_indices[top_loc_indices]
                
                similar_users_list = []
                for global_idx in final_indices:
                    s_uid = sorted_uids[global_idx]
                    score = float(user_scores[global_idx]) # Convert numpy float to native float
                    similar_users_list.append({
                        "id": s_uid,
                        "score": round(score, 4)
                    })
                    
                out_record = {
                    "user_id": uid,
                    "similar_users": similar_users_list
                }
            
            f.write(json.dumps(out_record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
