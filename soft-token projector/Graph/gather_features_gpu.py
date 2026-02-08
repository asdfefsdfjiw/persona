#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import glob
import argparse
from collections import defaultdict

import torch


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def zscore(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if x.shape[0] <= 1:
        return x
    mu = x.mean(dim=0, keepdim=True)
    sd = x.std(dim=0, keepdim=True) + eps
    return (x - mu) / sd


def main():
    parser = argparse.ArgumentParser(description="Gather domain features for GNN (V2)")
    parser.add_argument("--base_dir", type=str, default="Analyse", help="Base directory containing analysis subfolders")
    parser.add_argument("--output_file", type=str, default="domain_graph_data_gpt.pt", help="Output .pt file path")
    parser.add_argument("--global_zscore", action="store_true",
                        help="If set: z-score normalize ALL features (recommended).")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__)) if args.base_dir == "." else args.base_dir

    ENTITY_DIR = os.path.join(base_dir, "entity_analysis")
    INTENT_DIR = os.path.join(base_dir, "intent_analysis")
    PERSONALIZATION_DIR = os.path.join(base_dir, "personalization_analysis")
    STYLE_DIR = os.path.join(base_dir, "question_style_analysis")
    STATS_DIR = os.path.join(base_dir, "stats")

    output_path = os.path.join(base_dir, args.output_file)

    if not os.path.exists(ENTITY_DIR):
        raise FileNotFoundError(f"Directory not found: {ENTITY_DIR}")

    entity_files = glob.glob(os.path.join(ENTITY_DIR, "*_entity_analysis.json"))
    domains = set()
    for f in entity_files:
        name = os.path.basename(f).replace("_entity_analysis.json", "")
        if not name.startswith("._"):
            domains.add(name)

    if not domains:
        raise RuntimeError("No domain entity files found.")

    print(f"Found {len(domains)} potential domains.")

    valid_domains = []
    data_registry = defaultdict(dict)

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
            print(f"Skipping {d} due to missing analysis files.")

    if not valid_domains:
        raise RuntimeError("No valid domains with full analysis files found.")

    print(f"Processing {len(valid_domains)} validated domains: {valid_domains}")

    entity_keys = set()
    intent_keys = set()
    style_keys = set()

    for d in valid_domains:
        entity_keys.update(data_registry[d]["entity"].get("entity_distribution", {}).keys())
        intent_keys.update(data_registry[d]["intent"].get("intent_distribution", {}).keys())
        style_keys.update(data_registry[d]["style"].get("question_type_distribution", {}).keys())

    entity_keys = sorted(entity_keys)
    intent_keys = sorted(intent_keys)
    style_keys = sorted(style_keys)

    personalization_keys = [
        "new_entities", "context_relevance", "history_metadata_usage",
        "subject_change", "structure_change", "sentiment_style_change",
        "hedging_change", "interactivity"
    ]


    feats_entity = []
    feats_intent = []
    feats_style = []
    feats_person = []
    feats_stats = []

    # Stats keys (include extra_long TTR)
    stats_keys = [
        "avg_tokens_all", "avg_tokens_user", "rare_ratio", "subj_ratio",
        "rel_entropy", "topic_entropy",
        "ttr_short", "ttr_medium", "ttr_long", "ttr_extra_long"
    ]

    for d in valid_domains:
        # --- Entity section ---
        ent = data_registry[d]["entity"]
        edist = ent.get("entity_distribution", {})
        # IMPORTANT: include entity density (you previously missed this)
        density = float(ent.get("entity_density_per_100_tokens", 0.0))
        ent_vec = [density] + [float(edist.get(k, 0.0)) for k in entity_keys]
        feats_entity.append(ent_vec)

        # --- Intent section ---
        it = data_registry[d]["intent"].get("intent_distribution", {})
        feats_intent.append([float(it.get(k, 0.0)) for k in intent_keys])

        # --- Question style section ---
        st = data_registry[d]["style"].get("question_type_distribution", {})
        feats_style.append([float(st.get(k, 0.0)) for k in style_keys])

        # --- Personalization section ---
        pe = data_registry[d]["person"].get("personalization_scores", {})
        feats_person.append([float(pe.get(k, 0.0)) for k in personalization_keys])

        # --- Linguistic & topic stats ---
        stats = data_registry[d]["stats"]
        lf = stats.get("linguistic_features", {})
        tf = stats.get("topic_features", {})
        bucket = lf.get("bucket_ttr", {}) if isinstance(lf.get("bucket_ttr"), dict) else {}

        feats_stats.append([
            float(lf.get("avg_tokens_per_turn_all", 0.0)),
            float(lf.get("avg_tokens_per_turn_user", 0.0)),
            float(lf.get("rare_word_ratio", 0.0)),
            float(lf.get("subjective_ratio", 0.0)),
            float(lf.get("relation_entropy", 0.0)),
            float(tf.get("topic_entropy", 0.0)),
            float(bucket.get("short", 0.0)),
            float(bucket.get("medium", 0.0)),
            float(bucket.get("long", 0.0)),
            float(bucket.get("extra_long", 0.0)),
        ])

    # Convert to tensors (CPU)
    X_entity = torch.tensor(feats_entity, dtype=torch.float32)
    X_intent = torch.tensor(feats_intent, dtype=torch.float32)
    X_style = torch.tensor(feats_style, dtype=torch.float32)
    X_person = torch.tensor(feats_person, dtype=torch.float32)
    X_stats = torch.tensor(feats_stats, dtype=torch.float32)

    # Concatenate raw
    X_raw = torch.cat([X_entity, X_intent, X_style, X_person, X_stats], dim=1)

    # Normalization strategy:
    # - recommended: global z-score across ALL dimensions (better for similarity & GAE stability)
    X_norm = zscore(X_raw) if args.global_zscore else X_raw.clone()

    # Section ranges
    s0 = 0
    s1 = X_entity.shape[1]
    s2 = s1 + X_intent.shape[1]
    s3 = s2 + X_style.shape[1]
    s4 = s3 + X_person.shape[1]
    s5 = s4 + X_stats.shape[1]

    print(f"X_raw shape: {X_raw.shape}, X_norm shape: {X_norm.shape}")

    save_data = {
        "domain_names": valid_domains,
        "features_raw": X_raw,
        "features_norm": X_norm,
        "feature_sections": {
            "entity": (s0, s1),
            "intent": (s1, s2),
            "style": (s2, s3),
            "person": (s3, s4),
            "stats": (s4, s5),
        },
        "meta": {
            "entity_density_included": True,
            "entity_keys": entity_keys,
            "intent_keys": intent_keys,
            "style_keys": style_keys,
            "personalization_keys": personalization_keys,
            "stats_keys": stats_keys,
            "global_zscore": bool(args.global_zscore),
        }
    }

    torch.save(save_data, output_path)
    print(f"Saved aggregated data to {output_path}")


if __name__ == "__main__":
    main()


"""
python gather_features_gpu.py --global_zscore
"""