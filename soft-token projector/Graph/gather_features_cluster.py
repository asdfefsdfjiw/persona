import os
import json
import torch
import glob
import argparse
from collections import defaultdict

def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def main():
    parser = argparse.ArgumentParser(description="Gather domain features for GNN construction")
    parser.add_argument("--base_dir", type=str, default=".", help="Base directory containing analysis folders (entity_analysis, etc.)")
    parser.add_argument("--output_file", type=str, default="domain_graph_data.pt", help="Output .pt file path")
    args = parser.parse_args()

    # Define sub-directories based on base_dir (relative to this script or provided arg)
    if args.base_dir == ".":
        base_dir = os.path.dirname(os.path.abspath(__file__))
    else:
        base_dir = args.base_dir

    ENTITY_DIR = os.path.join(base_dir, "entity_analysis")
    INTENT_DIR = os.path.join(base_dir, "intent_analysis")
    PERSONALIZATION_DIR = os.path.join(base_dir, "personalization_analysis")
    STYLE_DIR = os.path.join(base_dir, "question_style_analysis")
    STATS_DIR = os.path.join(base_dir, "stats")
    
    output_path = os.path.join(base_dir, args.output_file)

    print(f"Scanning directories in {base_dir}...")

    if not os.path.exists(ENTITY_DIR):
        print(f"Error: Directory {ENTITY_DIR} not found.")
        return

    entity_files = glob.glob(os.path.join(ENTITY_DIR, "*_entity_analysis.json"))
    domains = set()
    for f in entity_files:
        name = os.path.basename(f).replace("_entity_analysis.json", "")
        # Filter out potential non-domain files
        if not name.startswith("._"): 
            domains.add(name)
    
    print(f"Found {len(domains)} potential domains: {list(domains)}")
    
    valid_domains = []
    data_registry = defaultdict(dict)
    
    # Check completeness
    for d in sorted(domains):
        paths = {
            "entity": os.path.join(ENTITY_DIR, f"{d}_entity_analysis.json"),
            "intent": os.path.join(INTENT_DIR, f"{d}_intent_analysis.json"),
            "person": os.path.join(PERSONALIZATION_DIR, f"{d}_personalization_analysis.json"),
            "style": os.path.join(STYLE_DIR, f"{d}_question_style_analysis.json"),
            "stats": os.path.join(STATS_DIR, f"{d}_stats_features.json"),
        }
        
        if all(os.path.exists(p) for p in paths.values()):
            valid_domains.append(d)
            for k, p in paths.items():
                data_registry[d][k] = load_json(p)
        else:
            print(f"Skipping {d} due to missing files (Expected in {base_dir} subfolders).")
            
    if not valid_domains:
        print("No valid domains found with full set of analysis files. Exiting.")
        return

    print(f"Processing {len(valid_domains)} validated domains.")

    entity_keys = set()
    intent_keys = set()
    style_keys = set()
    
    for d in valid_domains:
        entity_keys.update(data_registry[d]["entity"].get("entity_distribution", {}).keys())
        intent_keys.update(data_registry[d]["intent"].get("intent_distribution", {}).keys())
        style_keys.update(data_registry[d]["style"].get("question_type_distribution", {}).keys())
        
    entity_keys = sorted(list(entity_keys))
    intent_keys = sorted(list(intent_keys))
    style_keys = sorted(list(style_keys))
    

    feats_entity = []
    feats_intent = []
    feats_style = []
    feats_person = []
    feats_stats = []
    
    personalization_keys = [
        "new_entities", "context_relevance", "history_metadata_usage", 
        "subject_change", "structure_change", "sentiment_style_change", 
        "hedging_change", "interactivity"
    ]
    
    for d in valid_domains:
        # Entity
        edist = data_registry[d]["entity"].get("entity_distribution", {})
        feats_entity.append([edist.get(k, 0.0) for k in entity_keys])
        
        # Intent
        idist = data_registry[d]["intent"].get("intent_distribution", {})
        feats_intent.append([idist.get(k, 0.0) for k in intent_keys])
        
        # Style
        sdist = data_registry[d]["style"].get("question_type_distribution", {})
        feats_style.append([sdist.get(k, 0.0) for k in style_keys])
        
        # Personalization
        pdist = data_registry[d]["person"].get("personalization_scores", {})
        feats_person.append([pdist.get(k, 0.0) for k in personalization_keys])
        
        # Stats
        stats = data_registry[d]["stats"]
        lf = stats.get("linguistic_features", {})
        tf = stats.get("topic_features", {})
        
        stat_vec = [
            lf.get("avg_tokens_per_turn_all", 0),
            lf.get("avg_tokens_per_turn_user", 0),
            lf.get("rare_word_ratio", 0),
            lf.get("subjective_ratio", 0),
            lf.get("relation_entropy", 0),
            tf.get("topic_entropy", 0),
            # Handle potentially missing bucket_ttr
            lf.get("bucket_ttr", {}).get("short", 0) if isinstance(lf.get("bucket_ttr"), dict) else 0,
            lf.get("bucket_ttr", {}).get("medium", 0) if isinstance(lf.get("bucket_ttr"), dict) else 0,
            lf.get("bucket_ttr", {}).get("long", 0) if isinstance(lf.get("bucket_ttr"), dict) else 0,
        ]
        feats_stats.append(stat_vec)

    # Use CPU for data gathering to avoid dependency issues on head nodes without GPU
    print("Constructing tensors on CPU...")
    X_entity = torch.tensor(feats_entity, dtype=torch.float32)
    X_intent = torch.tensor(feats_intent, dtype=torch.float32)
    X_style = torch.tensor(feats_style, dtype=torch.float32)
    X_person = torch.tensor(feats_person, dtype=torch.float32)
    X_stats = torch.tensor(feats_stats, dtype=torch.float32)
    
    # Z-score Normalize Stats
    if X_stats.shape[0] > 1:
        stats_mean = X_stats.mean(dim=0)
        stats_std = X_stats.std(dim=0) + 1e-6
        X_stats_norm = (X_stats - stats_mean) / stats_std
    else:
        X_stats_norm = X_stats # Cannot normalize single sample properly
    
    # Concatenate
    X_full = torch.cat([X_entity, X_intent, X_style, X_person, X_stats_norm], dim=1)
    
    print(f"Final Feature Matrix Shape: {X_full.shape}")
    
    save_data = {
        "domain_names": valid_domains,
        "features": X_full, # Saved on CPU
        "feature_sections": {
            "entity": (0, X_entity.shape[1]),
            "intent": (X_entity.shape[1], X_entity.shape[1]+X_intent.shape[1]),
            "style": (X_entity.shape[1]+X_intent.shape[1], X_entity.shape[1]+X_intent.shape[1]+X_style.shape[1]),
            "person": (X_entity.shape[1]+X_intent.shape[1]+X_style.shape[1], X_entity.shape[1]+X_intent.shape[1]+X_style.shape[1]+X_person.shape[1]),
            "stats": (X_entity.shape[1]+X_intent.shape[1]+X_style.shape[1]+X_person.shape[1], X_full.shape[1])
        },
        "meta": {
            "entity_keys": entity_keys,
            "intent_keys": intent_keys,
            "style_keys": style_keys,
            "personalization_keys": personalization_keys,
            "stats_keys": ["avg_tokens_all", "avg_tokens_user", "rare_ratio", "subj_ratio", "rel_entropy", "topic_entropy", "ttr_short", "ttr_med", "ttr_long"]
        }
    }
    
    torch.save(save_data, output_path)
    print(f"Saved aggregated data to {output_path}")

if __name__ == "__main__":
    main()
