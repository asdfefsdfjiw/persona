#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional

import numpy as np
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer


# ----------------------------
# IO
# ----------------------------
def load_users_jsonl(file_path: Path) -> Dict[int, Dict[str, str]]:
    """
    Expect each line:
      {"user_id": <int/str>, "preferences": {domain: dsp_text, ...}}
    Return:
      users[uid] = preferences_dict
    """
    users: Dict[int, Dict[str, str]] = {}
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            uid = data.get("user_id")
            if uid is None:
                continue
            uid = int(uid)
            prefs = data.get("preferences", {})
            if not isinstance(prefs, dict):
                prefs = {}
            # ensure all values are strings
            norm = {}
            for k, v in prefs.items():
                if v is None:
                    continue
                norm[str(k)] = str(v)
            users[uid] = norm
    return users


# ----------------------------
# Preference filtering / combining
# ----------------------------
DEFAULT_INVALID_SUBSTRINGS = [
    "No data available",
    "No clear preference",
    "Insufficient evidence",
]

def is_valid_preference(pref: Any, invalid_substrings: List[str]) -> bool:
    if not pref or not isinstance(pref, str):
        return False
    cleaned = pref.strip()
    if not cleaned:
        return False
    for s in invalid_substrings:
        if s in cleaned:
            return False
    return True


def combine_preferences(
    preferences_dict: Dict[str, str],
    domains: List[str],
    invalid_substrings: List[str],
    include_domain_tags: bool = True
) -> str:
    """
    Convert bullet DSP to one text block used for embedding.
    """
    texts: List[str] = []
    for d in domains:
        pref = preferences_dict.get(d, "")
        if is_valid_preference(pref, invalid_substrings):
            # strip bullets
            lines = []
            for line in pref.split("\n"):
                line = line.strip()
                if not line:
                    continue
                if line.startswith("•"):
                    line = line.split("•", 1)[-1].strip()
                lines.append(line)
            clean_text = " ".join(lines).strip()
            if clean_text:
                if include_domain_tags:
                    texts.append(f"[{d}] {clean_text}")
                else:
                    texts.append(clean_text)
    return " ".join(texts).strip()


def infer_shared_domains(
    support_users: Dict[int, Dict[str, str]],
    query_users: Dict[int, Dict[str, str]],
    target_domain: str
) -> List[str]:
    """
    Shared domains = intersection of domains appearing in both files, excluding target_domain.
    """
    support_domains = set()
    for prefs in support_users.values():
        support_domains.update(prefs.keys())

    query_domains = set()
    for prefs in query_users.values():
        query_domains.update(prefs.keys())

    shared = sorted(list((support_domains & query_domains) - {target_domain}))
    return shared


# ----------------------------
# Main matching
# ----------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Generic cross-domain preference transfer: match users by shared-domain DSP and extract target-domain DSP from top-k supports."
    )
    parser.add_argument("--support_file", type=str, required=True, help="JSONL file with M users and includes target domain DSP.")
    parser.add_argument("--query_file", type=str, required=True, help="JSONL file with X users; does NOT include target domain DSP (usually).")
    parser.add_argument("--output_file", type=str, required=True, help="Output JSONL path.")

    parser.add_argument("--target_domain", type=str, required=True, help="Name of target domain to transfer (must exist in support file).")

    parser.add_argument("--embed_model_path", type=str, required=True, help="Local SentenceTransformer model path (e.g., /data/all-MiniLM-L6-v2).")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--sim_threshold", type=float, default=0.65, help="Cosine similarity threshold.")
    parser.add_argument("--batch_size", type=int, default=32, help="Embedding batch size for SentenceTransformer.")
    parser.add_argument("--device", type=str, default=None, help="Optional: cuda / cuda:0 / cpu (SentenceTransformer).")

    parser.add_argument("--shared_domains", type=str, default=None,
                        help="Optional comma-separated domain list to use for matching. If not set, auto-infer intersection excluding target_domain.")
    parser.add_argument("--include_domain_tags", action="store_true",
                        help="If set, prefix each domain block with [Domain] when building embeddings (recommended).")

    parser.add_argument("--invalid_substrings", type=str, default=None,
                        help="Optional comma-separated substrings regarded as invalid DSP placeholders.")

    args = parser.parse_args()

    support_file = Path(args.support_file)
    query_file = Path(args.query_file)
    output_file = Path(args.output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    invalid_substrings = DEFAULT_INVALID_SUBSTRINGS
    if args.invalid_substrings:
        invalid_substrings = [x.strip() for x in args.invalid_substrings.split(",") if x.strip()]

    print("Loading users...")
    support_users = load_users_jsonl(support_file)
    query_users = load_users_jsonl(query_file)

    if not support_users:
        raise ValueError("support_users is empty.")
    if not query_users:
        raise ValueError("query_users is empty.")

    target_domain = args.target_domain

    # Determine shared domains
    if args.shared_domains:
        shared_domains = [d.strip() for d in args.shared_domains.split(",") if d.strip()]
        if target_domain in shared_domains:
            shared_domains = [d for d in shared_domains if d != target_domain]
    else:
        shared_domains = infer_shared_domains(support_users, query_users, target_domain)

    if not shared_domains:
        raise ValueError(
            f"No shared domains found for matching after excluding target_domain='{target_domain}'. "
            f"Provide --shared_domains explicitly or check your input files."
        )

    # Build valid support pool: must have non-empty combined shared-domain text
    valid_support_ids: List[int] = []
    valid_support_texts: List[str] = []
    for uid, prefs in support_users.items():
        text = combine_preferences(
            prefs, shared_domains,
            invalid_substrings=invalid_substrings,
            include_domain_tags=args.include_domain_tags
        )
        if text:
            valid_support_ids.append(uid)
            valid_support_texts.append(text)

    if not valid_support_ids:
        raise ValueError("No valid support users with non-empty shared-domain DSP text after filtering.")

    print(f"Support users total: {len(support_users)}")
    print(f"Valid support users for matching: {len(valid_support_ids)}")
    print(f"Query users total: {len(query_users)}")
    print(f"Shared domains used for matching ({len(shared_domains)}): {shared_domains}")
    print(f"Target domain to transfer: {target_domain}")
    print(f"Top-K={args.top_k}, sim_threshold={args.sim_threshold}")

    # Load embedding model
    print("Loading SentenceTransformer model...")
    st_kwargs = {}
    if args.device:
        st_kwargs["device"] = args.device
    model = SentenceTransformer(args.embed_model_path, **st_kwargs)

    # Encode supports
    print("Encoding support user profiles...")
    support_embeddings = model.encode(
        valid_support_texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False
    )

    # Process queries
    with open(output_file, "w", encoding="utf-8") as out_f:
        for q_uid in tqdm(sorted(query_users.keys()), desc="Processing query users"):
            q_prefs = query_users[q_uid]
            q_text = combine_preferences(
                q_prefs, shared_domains,
                invalid_substrings=invalid_substrings,
                include_domain_tags=args.include_domain_tags
            )

            if not q_text:
                result = {
                    "query_user_id": q_uid,
                    "shared_domains_used": shared_domains,
                    "matched_support_users": [],
                    "target_domain": target_domain,
                    "target_preferences_from_matches": {},
                    "note": "No valid preferences in shared domains for this query user"
                }
                out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
                continue

            q_emb = model.encode(
                [q_text],
                batch_size=1,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=False
            )[0]

            sims = cosine_similarity(q_emb.reshape(1, -1), support_embeddings)[0]  # (N_support,)

            # threshold filter
            mask = sims >= args.sim_threshold
            if not np.any(mask):
                result = {
                    "query_user_id": q_uid,
                    "shared_domains_used": shared_domains,
                    "matched_support_users": [],
                    "target_domain": target_domain,
                    "target_preferences_from_matches": {},
                    "note": f"No support user meets similarity threshold ({args.sim_threshold})"
                }
                out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
                continue

            valid_idx = np.where(mask)[0]
            valid_sims = sims[valid_idx]
            top_k = min(args.top_k, len(valid_idx))
            top_local = np.argsort(valid_sims)[-top_k:][::-1]
            top_global_idx = valid_idx[top_local]

            matched_support_list = []
            target_prefs_from_matches = {}

            for idx in top_global_idx:
                s_uid = valid_support_ids[idx]
                sim = float(sims[idx])

                matched_support_list.append({
                    "support_user_id": s_uid,
                    "similarity": sim
                })

                # extract target-domain DSP from support
                s_target = support_users[s_uid].get(target_domain, "")
                if is_valid_preference(s_target, invalid_substrings):
                    lines = [ln.strip() for ln in s_target.split("\n") if ln.strip()]
                    bullets = [ln for ln in lines if ln.startswith("•")]
                    target_prefs_from_matches[f"user_{s_uid}"] = bullets if bullets else [s_target.strip()]
                else:
                    target_prefs_from_matches[f"user_{s_uid}"] = ["• No target-domain preference available."]

            result = {
                "query_user_id": q_uid,
                "shared_domains_used": shared_domains,
                "matched_support_users": matched_support_list,
                "target_domain": target_domain,
                "target_preferences_from_matches": target_prefs_from_matches
            }
            out_f.write(json.dumps(result, ensure_ascii=False) + "\n")

    print(f" Done! Results saved to {output_file}")


if __name__ == "__main__":
    main()


"""
python find_similar_user.py \
  --query_file /home/wangxf/HiCUPID-main/P_data/PersonalResult/0_499_AMMBF_dsp_v3.jsonl \
  --support_file /home/wangxf/HiCUPID-main/P_data/PersonalResult/500_1249_AMMBF_dsp_v3.jsonl \
  --output_file /home/wangxf/HiCUPID-main/P_data/0_499_transfer_pref_fashion.jsonl \
  --target_domain Fashion \
  --embed_model_path /data/all-MiniLM-L6-v2 \
  --shared_domains "Art,Movie,Music,Beauty" \
  --top_k 2 \
  --sim_threshold 0.65 \
  --include_domain_tags
"""
