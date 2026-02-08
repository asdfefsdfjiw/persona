# paper/scripts/01_build_views_from_csv.py
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
import torch

from src.preprocess import (
    preprocess_simplex_view, preprocess_ratio_view, preprocess_pos_scalar_view
)
from src.reliability import (
    compute_reliability_simplex, compute_reliability_ratio, compute_reliability_scalar
)
from src.keyword_ot import (
    load_keywords_json, embed_keywords, learn_ot_prototypes_and_alpha,
    estimate_domain_gaussians
)

def col_startswith(df: pd.DataFrame, prefix: str) -> list[str]:
    return [c for c in df.columns if c.startswith(prefix)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, required=True)
    ap.add_argument("--out", type=str, default="views.pt")
    ap.add_argument("--do_whiten", type=int, default=1)
    # keyword options
    ap.add_argument("--keywords_json", type=str, default="")
    ap.add_argument("--kw_model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--kw_topk", type=int, default=128)
    ap.add_argument("--kw_prototypes", type=int, default=64)
    ap.add_argument("--kw_steps", type=int, default=300)
    ap.add_argument("--kw_eps", type=float, default=0.05)
    ap.add_argument("--kw_lr", type=float, default=5e-2)
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    domains = df["domain"].tolist()
    N = len(domains)
    do_whiten = bool(args.do_whiten)

    # counts for reliability
    n_text = df["total_texts_analyzed"].to_numpy(dtype=np.float32)
    n_query = df["total_user_queries_intent"].to_numpy(dtype=np.float32)
    n_qa = df["total_qa_pairs"].to_numpy(dtype=np.float32)

    # --- Views from CSV ---
    entity_cols = col_startswith(df, "entity_")
    intent_cols = col_startswith(df, "intent_")
    q_cols = col_startswith(df, "question_")
    personal_cols = col_startswith(df, "personal_")

    # note: entity_density is separate
    entity_density = df[["entity_density_per_100_tokens"]].to_numpy(dtype=np.float32)

    # Linguistic/stat features
    ling_cols = [
        "avg_tokens_per_turn_all", "avg_tokens_per_turn_user",
        "rare_word_ratio", "subjective_ratio",
        "bucket_ttr_short", "bucket_ttr_medium", "bucket_ttr_long", "bucket_ttr_extra_long",
        "relation_entropy",
    ]
    topic_entropy = df[["topic_entropy"]].to_numpy(dtype=np.float32)

    E_dist = df[entity_cols].to_numpy(dtype=np.float32)
    I_dist = df[intent_cols].to_numpy(dtype=np.float32)
    Q_dist = df[q_cols].to_numpy(dtype=np.float32)
    P_ratio = df[personal_cols].to_numpy(dtype=np.float32)

    # split linguistic into ratio & scalar
    L_scalar = df[["avg_tokens_per_turn_all", "avg_tokens_per_turn_user", "relation_entropy"]].to_numpy(dtype=np.float32)
    L_ratio = df[["rare_word_ratio", "subjective_ratio",
                  "bucket_ttr_short", "bucket_ttr_medium", "bucket_ttr_long", "bucket_ttr_extra_long"]].to_numpy(dtype=np.float32)

    # preprocess per view
    views = {}
    reliab = {}

    # Simplex views
    views["E_dist"] = preprocess_simplex_view(E_dist, shrink_lam=0.02, do_whiten=do_whiten)
    reliab["E_dist"] = compute_reliability_simplex(E_dist, n_text, delta=0.05, tau=1.0)

    views["I_dist"] = preprocess_simplex_view(I_dist, shrink_lam=0.02, do_whiten=do_whiten)
    reliab["I_dist"] = compute_reliability_simplex(I_dist, n_query, delta=0.05, tau=1.0)

    views["Q_dist"] = preprocess_simplex_view(Q_dist, shrink_lam=0.02, do_whiten=do_whiten)
    reliab["Q_dist"] = compute_reliability_simplex(Q_dist, n_query, delta=0.05, tau=1.0)

    # Ratio views
    views["P_ratio"] = preprocess_ratio_view(P_ratio, do_whiten=do_whiten)
    reliab["P_ratio"] = compute_reliability_ratio(P_ratio, n_qa, delta=0.05, tau=1.0)

    views["L_ratio"] = preprocess_ratio_view(L_ratio, do_whiten=do_whiten)
    reliab["L_ratio"] = compute_reliability_ratio(np.clip(L_ratio, 0.0, 1.0), n_text, delta=0.05, tau=1.0)

    # Positive scalar views
    views["E_den"] = preprocess_pos_scalar_view(entity_density, do_whiten=False)
    reliab["E_den"] = compute_reliability_scalar(entity_density, n_text, delta=0.05, tau=1.0)

    views["L_scalar"] = preprocess_pos_scalar_view(L_scalar, do_whiten=False)
    reliab["L_scalar"] = compute_reliability_scalar(L_scalar, n_text, delta=0.05, tau=1.0)

    views["T_scalar"] = preprocess_pos_scalar_view(topic_entropy, do_whiten=False)
    reliab["T_scalar"] = compute_reliability_scalar(topic_entropy, n_text, delta=0.05, tau=1.0)

    # --- Optional Keyword view: top128 -> 64 OT prototypes -> alpha (simplex in R^64) ---
    kw_info = None
    if args.keywords_json:
        kw_data = load_keywords_json(args.keywords_json)
        embs_list, w_list = embed_keywords(domains, kw_data, args.kw_model, topk=args.kw_topk)
        proto, alpha = learn_ot_prototypes_and_alpha(
            embs_list, w_list,
            num_prototypes=args.kw_prototypes,
            steps=args.kw_steps,
            lr=args.kw_lr,
            eps=args.kw_eps,
            sinkhorn_iters=60,
            seed=42,
            device=args.device,
        )
        # alpha is (N,64) simplex. preprocess as simplex view (CLR+whiten+L2) for graph usage,
        # but also save raw alpha for OT fusion later.
        views["K_kw"] = preprocess_simplex_view(alpha, shrink_lam=0.01, do_whiten=do_whiten)
        reliab["K_kw"] = compute_reliability_simplex(alpha, n_text, delta=0.05, tau=1.0)
        
        # Estimate Gaussians for Bures/W2 view
        mus_g, sigmas_g = estimate_domain_gaussians(embs_list, w_list, reg=1e-5)
        
        # Create vector feature for G_kw: [mu, diag(sigma)]
        # We only use diagonal of sigma for the feature vector to keep dims reasonable
        # (The graph construction in 02 uses full sigma for W2 distance)
        g_feats = []
        for i in range(N):
            m_vec = mus_g[i]
            s_diag = np.diag(sigmas_g[i])
            g_feats.append(np.concatenate([m_vec, s_diag]))
        g_feats = np.stack(g_feats) # (N, 2M)
        
        # Preprocess general continuous view (no log/logit constraints)
        # Just robust scaling + whitening
        from src.preprocess import robust_z, whiten_shrinkage, l2norm
        X_g = robust_z(g_feats)
        if do_whiten and X_g.shape[1] > 1:
            X_g = whiten_shrinkage(X_g)
        views["G_kw"] = l2norm(X_g)
        reliab["G_kw"] = reliab["K_kw"]

        kw_info = {
            "proto": proto,          # (64,M)
            "alpha_raw": alpha,      # (N,64)
            "mus_g": mus_g,          # (N,M)
            "sigmas_g": sigmas_g,    # (N,M,M)
            "kw_model": args.kw_model,
            "kw_topk": args.kw_topk,
            "kw_prototypes": args.kw_prototypes,
        }

    payload = {
        "domains": domains,
        "counts": {
            "n_text": n_text,
            "n_query": n_query,
            "n_qa": n_qa,
        },
        "views": {k: torch.tensor(v, dtype=torch.float32) for k, v in views.items()},
        "reliability": {k: torch.tensor(v, dtype=torch.float32) for k, v in reliab.items()},
        "kw_info": kw_info,
        "meta": {"do_whiten": do_whiten},
    }
    torch.save(payload, args.out)
    print(f"Saved views to {args.out}. Views={list(views.keys())}")

if __name__ == "__main__":
    main()
