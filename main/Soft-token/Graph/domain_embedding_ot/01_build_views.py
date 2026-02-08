#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import os
import glob
import json
import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch

from mv_utils import (
    clr_transform,
    logit_transform,
    robust_zscore,
    zscore,
    l2_normalize,
    normalize_rows,
)


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@dataclass
class ViewPack:
    names: List[str]
    X: torch.Tensor  # (N, D)
    n_eff: torch.Tensor  # (N,)


def bernstein_bound(u: torch.Tensor, n: torch.Tensor, delta: float = 0.05, eps: float = 1e-12) -> torch.Tensor:
    """A scalar deviation upper bound b(u,n). u can be any uncertainty proxy >=0."""
    n = torch.clamp(n, min=1.0)
    ln = float(np.log(1.0 / delta))
    return torch.sqrt(2.0 * u * ln / (n + eps) + eps) + (3.0 * ln) / (n + eps)


def reliability_from_proxy(u: torch.Tensor, n: torch.Tensor, delta: float = 0.05, tau: float = 1.0) -> torch.Tensor:
    b = bernstein_bound(u, n, delta=delta)
    r = torch.exp(-b / tau)
    return torch.clamp(r, min=1e-6, max=1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyse_dir", type=str, default="Analyse")
    ap.add_argument("--out", type=str, default="views.pt")
    ap.add_argument("--kw_model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--kw_topk", type=int, default=10)
    ap.add_argument("--kw_dim", type=int, default=32)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--global_norm", action="store_true", help="Apply global z-score after per-view transforms")
    args = ap.parse_args()

    base = args.analyse_dir
    ENTITY_DIR = os.path.join(base, "entity_analysis")
    INTENT_DIR = os.path.join(base, "intent_analysis")
    PERS_DIR = os.path.join(base, "personalization_analysis")
    STYLE_DIR = os.path.join(base, "question_style_analysis")
    STATS_DIR = os.path.join(base, "stats")

    entity_files = glob.glob(os.path.join(ENTITY_DIR, "*_entity_analysis.json"))
    domains = []
    for f in entity_files:
        name = os.path.basename(f).replace("_entity_analysis.json", "")
        if not name.startswith("._"):
            domains.append(name)
    domains = sorted(set(domains))
    if not domains:
        raise RuntimeError(f"No domains found under {ENTITY_DIR}")

    # load and check completeness
    reg: Dict[str, Dict[str, dict]] = {}
    valid = []
    for d in domains:
        paths = {
            "entity": os.path.join(ENTITY_DIR, f"{d}_entity_analysis.json"),
            "intent": os.path.join(INTENT_DIR, f"{d}_intent_analysis.json"),
            "pers": os.path.join(PERS_DIR, f"{d}_personalization_analysis.json"),
            "style": os.path.join(STYLE_DIR, f"{d}_question_style_analysis.json"),
            "stats": os.path.join(STATS_DIR, f"{d}_stats_features.json"),
        }
        if all(os.path.exists(p) for p in paths.values()):
            valid.append(d)
            reg[d] = {k: load_json(p) for k, p in paths.items()}

    if not valid:
        raise RuntimeError("No valid domains with full analysis files.")

    # union keys
    ent_keys, it_keys, qt_keys = set(), set(), set()
    for d in valid:
        ent_keys.update(reg[d]["entity"].get("entity_distribution", {}).keys())
        it_keys.update(reg[d]["intent"].get("intent_distribution", {}).keys())
        qt_keys.update(reg[d]["style"].get("question_type_distribution", {}).keys())
    ent_keys = sorted(ent_keys)
    it_keys = sorted(it_keys)
    qt_keys = sorted(qt_keys)

    pers_keys = [
        "new_entities",
        "context_relevance",
        "history_metadata_usage",
        "subject_change",
        "structure_change",
        "sentiment_style_change",
        "hedging_change",
        "interactivity",
    ]

    # Build per-view raw tensors
    E_list, I_list, Q_list, P_list, L_list, T_list = [], [], [], [], [], []
    n_text, n_query, n_qa = [], [], []
    keywords_per_domain: List[List[str]] = []

    for d in valid:
        ent = reg[d]["entity"]
        it = reg[d]["intent"]
        st = reg[d]["style"]
        pe = reg[d]["pers"]
        stats = reg[d]["stats"]

        # effective sample sizes (provided in each file in your analysis; fallback to 0)
        n_text.append(float(ent.get("total_texts_analyzed", 0.0)))
        n_query.append(float(it.get("total_user_queries", 0.0)))
        n_qa.append(float(pe.get("total_qa_pairs", 0.0)))

        # Entity: density + dist
        density = float(ent.get("entity_density_per_100_tokens", 0.0))
        ed = ent.get("entity_distribution", {})
        E_list.append([density] + [float(ed.get(k, 0.0)) for k in ent_keys])

        # Intent dist
        idist = it.get("intent_distribution", {})
        I_list.append([float(idist.get(k, 0.0)) for k in it_keys])

        # Qtype dist
        qdist = st.get("question_type_distribution", {})
        Q_list.append([float(qdist.get(k, 0.0)) for k in qt_keys])

        # Personalization 8
        ps = pe.get("personalization_scores", {})
        P_list.append([float(ps.get(k, 0.0)) for k in pers_keys])

        # Linguistic features
        lf = stats.get("linguistic_features", {})
        tf = stats.get("topic_features", {})
        bucket = lf.get("bucket_ttr", {}) if isinstance(lf.get("bucket_ttr"), dict) else {}
        L_list.append([
            float(lf.get("avg_tokens_per_turn_all", 0.0)),
            float(lf.get("avg_tokens_per_turn_user", 0.0)),
            float(lf.get("rare_word_ratio", 0.0)),
            float(lf.get("subjective_ratio", 0.0)),
            float(lf.get("relation_entropy", 0.0)),
            float(bucket.get("short", 0.0)),
            float(bucket.get("medium", 0.0)),
            float(bucket.get("long", 0.0)),
            float(bucket.get("extra_long", 0.0)),
        ])

        # Topic entropy
        T_list.append([float(tf.get("topic_entropy", 0.0))])

        # Keywords
        kws = tf.get("top_keywords", [])
        if not isinstance(kws, list):
            kws = []
        keywords_per_domain.append([str(x) for x in kws][: max(args.kw_topk, 0)])

    device = torch.device("cpu")
    E = torch.tensor(E_list, dtype=torch.float32, device=device)
    I = torch.tensor(I_list, dtype=torch.float32, device=device)
    Q = torch.tensor(Q_list, dtype=torch.float32, device=device)
    P = torch.tensor(P_list, dtype=torch.float32, device=device)
    L = torch.tensor(L_list, dtype=torch.float32, device=device)
    T = torch.tensor(T_list, dtype=torch.float32, device=device)

    n_text_t = torch.tensor(n_text, dtype=torch.float32, device=device)
    n_query_t = torch.tensor(n_query, dtype=torch.float32, device=device)
    n_qa_t = torch.tensor(n_qa, dtype=torch.float32, device=device)

    # ---------------- transforms (per view) ----------------
    # Distributions: take the distribution part only, CLR transform; keep density separately.
    E_density = E[:, :1]
    E_dist = normalize_rows(E[:, 1:])
    E_dist = clr_transform(E_dist)
    E_density_t = robust_zscore(torch.log1p(E_density))
    E_feat = torch.cat([E_density_t, zscore(E_dist)], dim=1)

    I_dist = normalize_rows(I)
    I_feat = zscore(clr_transform(I_dist))

    Q_dist = normalize_rows(Q)
    Q_feat = zscore(clr_transform(Q_dist))

    # Personalization in [0,1]: logit
    P_feat = zscore(logit_transform(P))

    # Linguistic: mixed
    # tokens: log1p + robust; ratios/logit; entropy zscore; ttr/logit
    L_tokens = robust_zscore(torch.log1p(L[:, 0:2]))
    L_ratios = zscore(logit_transform(L[:, 2:4]))
    L_ent = zscore(L[:, 4:5])
    L_ttr = zscore(logit_transform(L[:, 5:]))
    L_feat = torch.cat([L_tokens, L_ratios, L_ent, L_ttr], dim=1)

    T_feat = zscore(T)

    # optional global norm after per-view
    if args.global_norm:
        for name, X in [("E", E_feat), ("I", I_feat), ("Q", Q_feat), ("P", P_feat), ("L", L_feat), ("T", T_feat)]:
            pass

    # ---------------- reliability proxies ----------------
    # We use a simple uncertainty proxy that depends on feature dispersion and sample size.
    # For distribution views, proxy: sum p(1-p) (bounded) using ORIGINAL smoothed distribution.

    def dist_uncertainty(Psimplex: torch.Tensor) -> torch.Tensor:
        # Psimplex: (N,K)
        return (Psimplex * (1 - Psimplex)).sum(dim=1)

    u_E = dist_uncertainty(normalize_rows(E[:, 1:]))  # ignore density
    u_I = dist_uncertainty(normalize_rows(I))
    u_Q = dist_uncertainty(normalize_rows(Q))

    # For ratio view P, use sum x(1-x)
    u_P = (P * (1 - P)).sum(dim=1)

    # For continuous L/T, proxy by per-sample absolute deviation from median (robust)
    med_L = L_feat.median(dim=0).values
    u_L = (L_feat - med_L).abs().mean(dim=1)
    med_T = T_feat.median(dim=0).values
    u_T = (T_feat - med_T).abs().mean(dim=1)

    # Build reliability per view using appropriate n_eff
    r_E = reliability_from_proxy(u_E, n_text_t, delta=args.delta, tau=args.tau)
    r_I = reliability_from_proxy(u_I, n_query_t, delta=args.delta, tau=args.tau)
    r_Q = reliability_from_proxy(u_Q, n_query_t, delta=args.delta, tau=args.tau)
    r_P = reliability_from_proxy(u_P, n_qa_t, delta=args.delta, tau=args.tau)
    r_L = reliability_from_proxy(u_L, n_text_t, delta=args.delta, tau=args.tau)
    r_T = reliability_from_proxy(u_T, n_text_t, delta=args.delta, tau=args.tau)

    # ---------------- keyword32 view ----------------
    # Encode per-domain keywords into a single sentence and embed.
    kw_sentences = []
    for kws in keywords_per_domain:
        if len(kws) == 0:
            kw_sentences.append("")
        else:
            kw_sentences.append(", ".join(kws))

    try:
        from sentence_transformers import SentenceTransformer
        from sklearn.decomposition import PCA

        model = SentenceTransformer(args.kw_model)
        emb = model.encode(kw_sentences, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)
        # PCA to kw_dim
        pca = PCA(n_components=args.kw_dim, random_state=42)
        emb32 = pca.fit_transform(emb)
        K_feat = torch.tensor(emb32, dtype=torch.float32)
        K_feat = zscore(K_feat)

        # reliability for keyword view: treat like text-derived (n_text) + proxy by norm dispersion
        u_K = (K_feat - K_feat.median(dim=0).values).abs().mean(dim=1)
        r_K = reliability_from_proxy(u_K, n_text_t, delta=args.delta, tau=args.tau)

    except Exception as e:
        print(f"[WARN] Keyword view disabled due to error: {e}")
        K_feat = torch.zeros((len(valid), args.kw_dim), dtype=torch.float32)
        r_K = torch.ones((len(valid),), dtype=torch.float32)

    # package
    views = {
        "domain_names": valid,
        "views": {
            "E": {"X": E_feat, "r": r_E, "n": n_text_t},
            "I": {"X": I_feat, "r": r_I, "n": n_query_t},
            "Q": {"X": Q_feat, "r": r_Q, "n": n_query_t},
            "P": {"X": P_feat, "r": r_P, "n": n_qa_t},
            "L": {"X": L_feat, "r": r_L, "n": n_text_t},
            "T": {"X": T_feat, "r": r_T, "n": n_text_t},
            "K": {"X": K_feat, "r": r_K, "n": n_text_t, "kw_topk": args.kw_topk, "kw_dim": args.kw_dim},
        },
        "meta": {
            "entity_keys": ent_keys,
            "intent_keys": it_keys,
            "qtype_keys": qt_keys,
            "pers_keys": pers_keys,
            "delta": args.delta,
            "tau": args.tau,
            "kw_model": args.kw_model,
        },
    }

    torch.save(views, args.out)
    print(f"Saved views to {args.out}. Domains={len(valid)}")


if __name__ == "__main__":
    main()
