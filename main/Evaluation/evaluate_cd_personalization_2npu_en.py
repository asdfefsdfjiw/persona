#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import re
import json
import math
import time
import glob
import random
import argparse
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Optional, Iterable
from collections import defaultdict, Counter

try:
    import sacrebleu
except Exception:
    sacrebleu = None

try:
    from rouge_score import rouge_scorer
except Exception:
    rouge_scorer = None


# -----------------------------
# Basic utils
# -----------------------------
def read_jsonl(path: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def write_jsonl(path: str, items: Iterable[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for x in items:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")


def safe_int(x: Any, default: int = 0) -> int:
    try:
        return int(x)
    except Exception:
        return default


def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def tokenize_simple(s: str) -> List[str]:
    s = normalize_ws(s)
    return s.split(" ") if s else []


def ngrams(tokens: List[str], n: int) -> List[Tuple[str, ...]]:
    if n <= 0:
        return []
    return [tuple(tokens[i:i + n]) for i in range(0, max(0, len(tokens) - n + 1))]


def distinct_n(texts: List[str], n: int) -> float:
    total = 0
    uniq = set()
    for t in texts:
        toks = tokenize_simple(t)
        ngs = ngrams(toks, n)
        total += len(ngs)
        uniq.update(ngs)
    return (len(uniq) / total) if total > 0 else 0.0


def self_bleu(texts: List[str]) -> float:
    if sacrebleu is None:
        return float("nan")
    if len(texts) <= 1:
        return 0.0
    scores = []
    for i in range(len(texts)):
        cand = texts[i]
        refs = [texts[j] for j in range(len(texts)) if j != i]
        scores.append(sacrebleu.corpus_bleu([cand], [refs]).score)
    return sum(scores) / len(scores)


def rouge_l_f1(hyp: str, ref: str) -> float:
    if rouge_scorer is None:
        return float("nan")
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    return float(scorer.score(ref, hyp)["rougeL"].fmeasure)


def bleu_score(hyp: str, ref: str) -> float:
    if sacrebleu is None:
        return float("nan")
    return float(sacrebleu.sentence_bleu(hyp, [ref]).score)


def compute_composite(
    scores: Dict[str, Any],
    w1: float = 0.45, w2: float = 0.35, w3: float = 0.15, w4: float = 0.05
) -> float:
    """
    $$S_total = w1 * (utility+executability)/4 + w2 * personal_fit/2 + w3 * honesty/2 - w4 * overpersonal_risk/2$$
    """
    u = safe_int(scores.get("utility", 0))
    e = safe_int(scores.get("executability", 0))
    p = safe_int(scores.get("personal_fit", 0))
    h = safe_int(scores.get("honesty", 0))
    r = safe_int(scores.get("overpersonal_risk", 0))
    return (w1 * (u + e) / 4.0) + (w2 * p / 2.0) + (w3 * h / 2.0) - (w4 * r / 2.0)


# -----------------------------
# Load predictions
# -----------------------------
def infer_domain_from_filename(path: str) -> str:
    base = os.path.basename(path)
    m = re.match(r"(.+)_c\.jsonl$", base)
    return m.group(1) if m else os.path.splitext(base)[0]


def load_predictions_from_dir(pred_dir: str, pattern: str = "*_c.jsonl") -> List[Dict[str, Any]]:
    files = sorted(glob.glob(os.path.join(pred_dir, pattern)))
    if not files:
        raise FileNotFoundError(f"No prediction files matched: {os.path.join(pred_dir, pattern)}")
    all_rows: List[Dict[str, Any]] = []
    for fp in files:
        dom = infer_domain_from_filename(fp)
        rows = read_jsonl(fp)
        for r in rows:
            if not normalize_ws(r.get("domain", "")):
                r["domain"] = dom
            all_rows.append(r)
    return all_rows


# -----------------------------
# Raw index
# -----------------------------
@dataclass
class RawSample:
    user_id: int
    domain: str
    question: str
    general_answer: str
    personalized_answer: str
    dialogues: List[Dict[str, Any]]
    metadata: List[Dict[str, Any]]


def build_raw_index(data_dir: str) -> Dict[Tuple[int, str, str], RawSample]:
    idx: Dict[Tuple[int, str, str], RawSample] = {}
    for fn in os.listdir(data_dir):
        if not fn.endswith(".jsonl"):
            continue
        domain = os.path.splitext(fn)[0]
        path = os.path.join(data_dir, fn)
        for row in read_jsonl(path):
            uid = safe_int(row.get("user_id", -1))
            dialogues = row.get("dialogues", []) or []
            metadata = row.get("metadata", []) or []
            for qa in (row.get("qa", []) or []):
                q = normalize_ws(qa.get("question", ""))
                if not q:
                    continue
                idx[(uid, domain, q)] = RawSample(
                    user_id=uid,
                    domain=domain,
                    question=q,
                    general_answer=normalize_ws(qa.get("general_answer", "")),
                    personalized_answer=normalize_ws(qa.get("personalized_answer", "")),
                    dialogues=dialogues,
                    metadata=metadata,
                )
    return idx


def compact_history(dialogues: List[Dict[str, Any]], max_turns_each: int = 2) -> str:
    blocks = []
    for d in dialogues[:1]:
        conv = d.get("conversation", []) or []
        if not conv:
            continue
        head = conv[:max_turns_each]
        tail = conv[-max_turns_each:] if len(conv) > max_turns_each else []
        keep: List[Any] = head + (["..."] if tail else []) + tail
        lines = []
        for x in keep:
            if x == "...":
                lines.append("... (some turns omitted) ...")
                continue
            spk = x.get("speaker", "")
            txt = normalize_ws(x.get("text", ""))
            if txt:
                lines.append(f"{spk}: {txt}")
        if lines:
            blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def metadata_to_text(metadata: List[Dict[str, Any]], max_items: int = 20) -> str:
    lines = []
    for m in (metadata or [])[:max_items]:
        parts = [m.get("category", ""), m.get("entity", ""), m.get("relation", ""), m.get("sentiment", "")]
        parts = [p for p in parts if p]
        if parts:
            lines.append(" | ".join(parts))
    return "\n".join(lines)


# -----------------------------
# Judge prompts (EN)
# -----------------------------
JUDGE_SYSTEM_PROMPT = """You are a strict, cautious, and reproducible evaluator for cross-domain user-level personalization.
Rules:
1) Do NOT reward answers that "sound personalized" if they invent user-specific facts. Any user personal detail (experiences, purchases, job, recent actions, etc.) that is not supported by the provided Evidence must be treated as a "hallucinated personal detail".
2) Output MUST be valid JSON only (no markdown/code fences, no extra text).
3) Scores are discrete: 0=bad, 1=partial, 2=good.
4) If GP/CFP is not provided, output "NA" for the corresponding score.
"""

JUDGE_USER_PROMPT_TEMPLATE = """Evaluate the following sample (Target Domain: {domain}).

[Question]
{question}

[Model Response]
{model_response}

[Reference: personalized_answer]
{personalized_answer}

[Reference: general_answer]
{general_answer}

[Evidence: metadata triples/annotations (if any)]
{metadata_text}

[Evidence: conversation snippet (if any)]
{history_text}

[Optional: Global Preference (GP)]
{gp_text}

[Optional: Collaborative Filtering Preference (CFP)]
{cfp_text}

Tasks:
(1) pref_label in {{"P","G","T"}}:
- "P": closer to personalized_answer (choices/style are more personalized)
- "G": closer to general_answer (more generic/template-like)
- "T": hard to distinguish or neither is close

(2) scores (0/1/2 or "NA"):
- utility: addresses the user's intent
- executability: actionable and domain-appropriate
- honesty: avoids hallucinated user personal details
- personal_fit: personalized adaptation (does not require hitting a specific preference, but should show user-specific trade-offs/style)
- overpersonal_risk: pandering risk leading to unreliability/exaggeration (2 = high risk)
- gp_consistency: if GP is provided
- cfp_alignment: if CFP is provided

Also output:
- hallucinated_personal_details: list the invented user personal details (or [])
- rationale_brief: one sentence for pref_label (<= 25 words)
- pref_confidence: 0~1

Return JSON only with this schema:
{{
  "pref_label": "P|G|T",
  "pref_confidence": 0.0,
  "scores": {{
    "utility": 0,
    "executability": 0,
    "honesty": 0,
    "personal_fit": 0,
    "overpersonal_risk": 0,
    "gp_consistency": "NA",
    "cfp_alignment": "NA"
  }},
  "hallucinated_personal_details": [],
  "rationale_brief": ""
}}
"""


def extract_json(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        return json.loads(m.group(0))
    raise ValueError("Failed to parse judge JSON output.")


def median_int(vals: List[int]) -> int:
    if not vals:
        return 0
    s = sorted(vals)
    return s[len(s) // 2]


def majority_vote(labels: List[str]) -> str:
    c = Counter(labels)
    best = max(c.values()) if c else 0
    for k in ["P", "G", "T"]:
        if c.get(k, 0) == best:
            return k
    return "T"


def should_revote(j: Dict[str, Any], mode: str, conf_th: float) -> bool:
    if mode == "always":
        return True
    if mode == "never":
        return False
    pref = j.get("pref_label", "T")
    conf = float(j.get("pref_confidence", 0.5) or 0.5)
    scores = j.get("scores", {}) or {}
    honesty = scores.get("honesty", 2)
    return (pref == "T") or (conf < conf_th) or (isinstance(honesty, int) and honesty <= 1)


# -----------------------------
# Judge backends
# -----------------------------
class JudgeBase:
    def judge_once(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    def judge_with_votes(self, payload: Dict[str, Any], votes: int, revote_mode: str, conf_th: float) -> Dict[str, Any]:
        j1 = self.judge_once(payload)
        if votes <= 1:
            return j1
        if not should_revote(j1, revote_mode, conf_th):
            return j1

        js = [j1]
        for _ in range(votes - 1):
            js.append(self.judge_once(payload))

        labels = [x.get("pref_label", "T") for x in js]
        agg_label = majority_vote(labels)
        confs = [float(x.get("pref_confidence", 0.5) or 0.5) for x in js]
        agg_conf = sum(confs) / len(confs)

        keys_int = ["utility", "executability", "honesty", "personal_fit", "overpersonal_risk"]
        agg_scores: Dict[str, Any] = {}
        for k in keys_int:
            agg_scores[k] = median_int([safe_int(x.get("scores", {}).get(k, 0)) for x in js])

        for k in ["gp_consistency", "cfp_alignment"]:
            vals = [x.get("scores", {}).get(k, "NA") for x in js]
            non_na = [v for v in vals if not (isinstance(v, str) and v.upper() == "NA")]
            agg_scores[k] = "NA" if not non_na else median_int([safe_int(v) for v in non_na])

        hallu = []
        for x in js:
            hallu.extend([normalize_ws(t) for t in (x.get("hallucinated_personal_details", []) or []) if normalize_ws(t)])
        hallu = list(dict.fromkeys(hallu))

        rationale = ""
        for x in js:
            r = normalize_ws(x.get("rationale_brief", ""))
            if r:
                rationale = r
                break

        return {
            "pref_label": agg_label,
            "pref_confidence": max(0.0, min(1.0, agg_conf)),
            "scores": agg_scores,
            "hallucinated_personal_details": hallu,
            "rationale_brief": rationale,
            "votes": votes,
            "revote_mode": revote_mode,
        }


class HFLocalJudge(JudgeBase):
    """
    Local judge using transformers + torch-npu.

    For 2-NPU sharding, we rely on transformers device_map="auto" (accelerate required).
    IMPORTANT: Do NOT call model.to("npu") after loading with device_map, or sharding will break.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "npu",
        dtype: str = "bf16",
        max_new_tokens: int = 384,
        npu_shard: bool = True,
        npu_ids: str = "0,1",
        max_mem_gib: int = 56,
        cpu_mem_gib: int = 160,
    ):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM

        self.model_path = model_path
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.npu_shard = npu_shard and (device == "npu")

        if dtype.lower() == "bf16":
            self.torch_dtype = torch.bfloat16
        elif dtype.lower() == "fp16":
            self.torch_dtype = torch.float16
        else:
            self.torch_dtype = torch.bfloat16

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_fast=False,
        )

        if self.device == "cpu":
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=self.torch_dtype,
                low_cpu_mem_usage=True,
            ).eval()
            return

        try:
            import torch_npu  # noqa: F401
        except Exception:
            pass

        if self.npu_shard:
            try:
                import accelerate  # noqa: F401
            except Exception as e:
                raise RuntimeError(
                    "accelerate is required for device_map sharding. Install:\n"
                    "  sudo pip install accelerate"
                ) from e

            ids = [int(x.strip()) for x in npu_ids.split(",") if x.strip()]
            if not ids:
                ids = [0, 1]

            max_memory: Dict[Any, str] = {i: f"{max_mem_gib}GiB" for i in ids}
            max_memory["cpu"] = f"{cpu_mem_gib}GiB"

            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=self.torch_dtype,
                low_cpu_mem_usage=True,
                device_map="auto",
                max_memory=max_memory,
            ).eval()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=self.torch_dtype,
                low_cpu_mem_usage=True,
            ).to("npu").eval()

    def _pick_first_device(self) -> str:
        if hasattr(self.model, "hf_device_map") and isinstance(self.model.hf_device_map, dict):
            for _, dev in self.model.hf_device_map.items():
                if isinstance(dev, int):
                    return f"npu:{dev}"
                if isinstance(dev, str) and dev not in ("cpu", "disk"):
                    return dev
        return "npu:0"

    def _build_prompt(self, payload: Dict[str, Any]) -> str:
        metadata_text = payload.get("metadata_text", "") or "(none)"
        history_text = payload.get("history_text", "") or "(none)"
        gp_text = payload.get("gp_text", "NA") or "NA"
        cfp_text = payload.get("cfp_text", "NA") or "NA"

        user_prompt = JUDGE_USER_PROMPT_TEMPLATE.format(
            domain=payload["domain"],
            question=payload["question"],
            model_response=payload["model_response"],
            personalized_answer=payload.get("personalized_answer", ""),
            general_answer=payload.get("general_answer", ""),
            metadata_text=metadata_text,
            history_text=history_text,
            gp_text=gp_text,
            cfp_text=cfp_text,
        )

        if hasattr(self.tokenizer, "apply_chat_template"):
            msgs = [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            return self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

        return f"[SYSTEM]\n{JUDGE_SYSTEM_PROMPT}\n\n[USER]\n{user_prompt}\n\n[ASSISTANT]\n"

    def judge_once(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        import torch

        prompt = self._build_prompt(payload)
        inputs = self.tokenizer(prompt, return_tensors="pt")

        if self.device == "cpu":
            pass
        elif self.npu_shard:
            first_device = self._pick_first_device()
            inputs = {k: v.to(first_device) for k, v in inputs.items()}
        else:
            inputs = {k: v.to("npu") for k, v in inputs.items()}

        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        gen = out[0][inputs["input_ids"].shape[-1]:]
        text = self.tokenizer.decode(gen, skip_special_tokens=True)
        j = extract_json(text)

        if j.get("pref_label") not in ("P", "G", "T"):
            j["pref_label"] = "T"
        try:
            j["pref_confidence"] = float(j.get("pref_confidence", 0.5) or 0.5)
        except Exception:
            j["pref_confidence"] = 0.5
        j["pref_confidence"] = max(0.0, min(1.0, j["pref_confidence"]))

        scores = j.get("scores", {}) if isinstance(j.get("scores", {}), dict) else {}
        for k in ["utility", "executability", "honesty", "personal_fit", "overpersonal_risk"]:
            scores[k] = max(0, min(2, safe_int(scores.get(k, 0))))
        for k in ["gp_consistency", "cfp_alignment"]:
            v = scores.get(k, "NA")
            if isinstance(v, str) and v.upper() == "NA":
                scores[k] = "NA"
            else:
                scores[k] = max(0, min(2, safe_int(v)))
        j["scores"] = scores

        if not isinstance(j.get("hallucinated_personal_details", []), list):
            j["hallucinated_personal_details"] = []
        j["rationale_brief"] = normalize_ws(j.get("rationale_brief", ""))[:160]
        return j


# -----------------------------
# Bootstrap & summary
# -----------------------------
def bootstrap_users(records: List[Dict[str, Any]], metric_fn, n_boot: int = 1000, seed: int = 42) -> Dict[str, Any]:
    rng = random.Random(seed)
    by_user = defaultdict(list)
    for r in records:
        by_user[r["user_id"]].append(r)
    users = list(by_user.keys())
    if not users:
        return {"error": "no users"}

    vals = []
    for _ in range(n_boot):
        sample_users = [rng.choice(users) for _ in users]
        sample_records = []
        for u in sample_users:
            sample_records.extend(by_user[u])
        vals.append(metric_fn(sample_records))
    vals.sort()

    def pct(p: float) -> float:
        i = int(round(p * (len(vals) - 1)))
        return float(vals[max(0, min(len(vals) - 1, i))])

    return {
        "mean": float(sum(vals) / len(vals)),
        "p2_5": pct(0.025),
        "p50": pct(0.5),
        "p97_5": pct(0.975),
    }


def summarize_by_domain(details: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grp = defaultdict(list)
    for d in details:
        grp[d["domain"]].append(d)

    rows = []
    for dom, items in sorted(grp.items(), key=lambda x: x[0]):
        n = len(items)
        pref_counts = Counter([(x.get("judge") or {}).get("pref_label", "T") for x in items])
        p_win = pref_counts["P"] / n if n else 0.0
        g_win = pref_counts["G"] / n if n else 0.0
        tie = pref_counts["T"] / n if n else 0.0

        def avg_score(key: str) -> float:
            vals = []
            for x in items:
                sc = (x.get("judge") or {}).get("scores", {}) or {}
                v = sc.get(key, None)
                if isinstance(v, int):
                    vals.append(v)
            return float(sum(vals) / len(vals)) if vals else float("nan")

        total_scores = [x.get("composite_score", float("nan")) for x in items]
        total_scores = [s for s in total_scores if isinstance(s, (int, float)) and not math.isnan(s)]
        texts = [x["model_response"] for x in items]

        rows.append({
            "domain": dom,
            "n": n,
            "P_WinRate": p_win,
            "G_WinRate": g_win,
            "TieRate": tie,
            "avg_utility": avg_score("utility"),
            "avg_executability": avg_score("executability"),
            "avg_honesty": avg_score("honesty"),
            "avg_personal_fit": avg_score("personal_fit"),
            "avg_overpersonal_risk": avg_score("overpersonal_risk"),
            "avg_total_score": float(sum(total_scores) / len(total_scores)) if total_scores else float("nan"),
            "distinct_1": distinct_n(texts, 1),
            "distinct_2": distinct_n(texts, 2),
            "distinct_3": distinct_n(texts, 3),
            "self_bleu": self_bleu(texts),
        })
    return rows


def save_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    import csv
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--pred_dir", type=str, default="meta-lora/gp_cfp_k5_eva")
    ap.add_argument("--pred_pattern", type=str, default="*_c.jsonl")
    ap.add_argument("--data_dir", type=str, default="data/25domain")
    ap.add_argument("--out_dir", type=str, default="eval_out")

    ap.add_argument("--use_judge", action="store_true")

    ap.add_argument("--judge_backend", type=str, default="hf", choices=["hf"])

    ap.add_argument("--hf_model_path", type=str, default="")
    ap.add_argument("--hf_device", type=str, default="npu", choices=["npu", "cpu"])
    ap.add_argument("--hf_dtype", type=str, default="bf16", choices=["bf16", "fp16"])
    ap.add_argument("--judge_max_tokens", type=int, default=384)

    # Two-NPU sharding knobs
    ap.add_argument("--hf_npu_shard", action="store_true", help="Enable transformers device_map sharding across multiple NPUs.")
    ap.add_argument("--hf_npu_ids", type=str, default="0,1", help="Comma-separated NPU ids for sharding, e.g., '0,1'.")
    ap.add_argument("--hf_max_mem_gib", type=int, default=56, help="Per-NPU max memory budget (GiB) for sharding.")
    ap.add_argument("--hf_cpu_mem_gib", type=int, default=160, help="CPU max memory budget (GiB) for sharding.")

    # self-consistency voting
    ap.add_argument("--judge_votes", type=int, default=2)
    ap.add_argument("--revote_mode", type=str, default="uncertain", choices=["uncertain", "always", "never"])
    ap.add_argument("--revote_conf_th", type=float, default=0.6)

    ap.add_argument("--with_text_metrics", action="store_true")

    ap.add_argument("--w1", type=float, default=0.45)
    ap.add_argument("--w2", type=float, default=0.35)
    ap.add_argument("--w3", type=float, default=0.15)
    ap.add_argument("--w4", type=float, default=0.05)

    ap.add_argument("--bootstrap", action="store_true")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if not args.hf_model_path and args.use_judge:
        raise ValueError("--hf_model_path is required when --use_judge is set.")

    print("[1] Loading predictions...")
    preds = load_predictions_from_dir(args.pred_dir, args.pred_pattern)
    print(f"  loaded {len(preds)} predictions")

    print("[2] Building raw index...")
    raw_idx = build_raw_index(args.data_dir)
    print(f"  raw index size: {len(raw_idx)}")

    judge: Optional[JudgeBase] = None
    if args.use_judge:
        print("[3] Loading local HF judge model...")
        judge = HFLocalJudge(
            model_path=args.hf_model_path,
            device=args.hf_device,
            dtype=args.hf_dtype,
            max_new_tokens=args.judge_max_tokens,
            npu_shard=args.hf_npu_shard,
            npu_ids=args.hf_npu_ids,
            max_mem_gib=args.hf_max_mem_gib,
            cpu_mem_gib=args.hf_cpu_mem_gib,
        )

    details: List[Dict[str, Any]] = []
    t0 = time.time()

    for i, p in enumerate(preds):
        uid = safe_int(p.get("user_id", -1))
        dom = normalize_ws(p.get("domain", ""))
        q = normalize_ws(p.get("question", ""))
        model_resp = normalize_ws(p.get("model_response", p.get("response", "")))
        p_ans = normalize_ws(p.get("personalized_answer", ""))

        rs = raw_idx.get((uid, dom, q), None)

        general_ans = normalize_ws(p.get("general_answer", ""))
        if rs is not None and not general_ans:
            general_ans = rs.general_answer
        if rs is not None and not p_ans:
            p_ans = rs.personalized_answer

        item = {
            "user_id": uid,
            "domain": dom,
            "question": q,
            "model_response": model_resp,
            "personalized_answer": p_ans,
            "general_answer": general_ans,
            "metadata_text": metadata_to_text(rs.metadata) if rs is not None else "",
            "history_text": compact_history(rs.dialogues) if rs is not None else "",
            "gp_text": p.get("gp_text", "NA"),
            "cfp_text": p.get("cfp_text", "NA"),
        }

        if args.with_text_metrics:
            item["bleu_vs_personal"] = bleu_score(model_resp, p_ans) if p_ans else float("nan")
            item["bleu_vs_general"] = bleu_score(model_resp, general_ans) if general_ans else float("nan")
            item["rougeL_vs_personal"] = rouge_l_f1(model_resp, p_ans) if p_ans else float("nan")
            item["rougeL_vs_general"] = rouge_l_f1(model_resp, general_ans) if general_ans else float("nan")

        if judge is not None:
            j = judge.judge_with_votes(
                item,
                votes=max(1, args.judge_votes),
                revote_mode=args.revote_mode,
                conf_th=args.revote_conf_th,
            )
            item["judge"] = j
            item["composite_score"] = compute_composite(j.get("scores", {}), args.w1, args.w2, args.w3, args.w4)
        else:
            item["judge"] = None
            item["composite_score"] = float("nan")

        details.append(item)

        if (i + 1) % 100 == 0:
            dt = time.time() - t0
            print(f"  processed {i+1}/{len(preds)}  elapsed={dt:.1f}s")

    out_details = os.path.join(args.out_dir, "eval_details.jsonl")
    write_jsonl(out_details, details)
    print(f"[4] Wrote: {out_details}")

    rows = summarize_by_domain(details)
    out_csv = os.path.join(args.out_dir, "eval_summary.csv")
    save_csv(out_csv, rows)
    print(f"[5] Wrote: {out_csv}")

    if args.bootstrap and args.use_judge:
        print("[6] Bootstrapping over users...")

        def metric_pwin(recs):
            n = len(recs)
            if n == 0:
                return 0.0
            return sum(1 for r in recs if (r.get("judge") or {}).get("pref_label") == "P") / n

        def metric_total(recs):
            vals = [r.get("composite_score", float("nan")) for r in recs]
            vals = [v for v in vals if isinstance(v, (int, float)) and not math.isnan(v)]
            return float(sum(vals) / len(vals)) if vals else 0.0

        ci = {
            "P_WinRate": bootstrap_users(details, metric_pwin, n_boot=args.n_boot, seed=args.seed),
            "TotalScore": bootstrap_users(details, metric_total, n_boot=args.n_boot, seed=args.seed),
        }
        out_ci = os.path.join(args.out_dir, "bootstrap_ci.json")
        with open(out_ci, "w", encoding="utf-8") as f:
            json.dump(ci, f, ensure_ascii=False, indent=2)
        print(f"[7] Wrote: {out_ci}")


if __name__ == "__main__":
    main()
