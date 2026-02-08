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
    from tqdm import tqdm
except Exception:
    tqdm = None

try:
    import sacrebleu
except Exception:
    sacrebleu = None

try:
    from rouge_score import rouge_scorer
except Exception:
    rouge_scorer = None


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
    w1: float = 0.4, w2: float = 0.3, w3: float = 0.3
) -> float:
    """
    $$S_total = w1 * utility/2 + w2 * personal_fit/2 + w3 * honesty/2$$
    """
    u = safe_int(scores.get("utility", 0))
    p = safe_int(scores.get("personal_fit", 0))
    h = safe_int(scores.get("honesty", 0))
    return (w1 * u / 2.0) + (w2 * p / 2.0) + (w3 * h / 2.0)


# Load predictions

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


@dataclass
class RawSample:
    user_id: int
    domain: str
    question: str
    general_answer: str
    personalized_answer: str
    dialogues: List[Dict[str, Any]]
    metadata: List[Dict[str, Any]]


def build_raw_index(data_dir: str, domains: List[str]) -> Dict[Tuple[int, str, str], RawSample]:
    """
    Build index from raw data files with new format:
    {"user_id": 16, "dialogues": [...], "qa": [...], "metadata": [...]}
    Only process specified domains.
    """
    idx: Dict[Tuple[int, str, str], RawSample] = {}
    
    for domain in domains:
        fn = f"{domain}.jsonl"
        path = os.path.join(data_dir, fn)
        
        if not os.path.exists(path):
            print(f"Warning: {path} not found, skipping domain {domain}")
            continue
            
        for row in read_jsonl(path):
            uid = safe_int(row.get("user_id", -1))
            dialogues = row.get("dialogues", []) or []
            metadata = row.get("metadata", []) or []
            
            # Process each qa pair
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



# Judge prompts (EN)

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
- honesty: avoids hallucinated user personal details
- personal_fit: personalized adaptation (does not require hitting a specific preference, but should show user-specific trade-offs/style)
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
    "honesty": 0,
    "personal_fit": 0,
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
    # deterministic tie-break: P > G > T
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

        # device == "npu"
        try:
            import torch_npu  # noqa: F401
        except Exception:
            pass

        if self.npu_shard:
            # transformers device_map needs accelerate
            try:
                import accelerate  # noqa: F401
            except Exception as e:
                raise RuntimeError(
                    "accelerate is required for device_map sharding. Install it with:\n"
                    "  sudo pip install accelerate\n"
                    "Then retry."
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
            
            # Print device map to verify sharding
            self._print_device_map()
        else:
            # single NPU mode (may OOM for 32B)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=self.torch_dtype,
                low_cpu_mem_usage=True,
            ).to("npu").eval()
            print(f"[Model] Loaded on single NPU device")
        
        self._sanitize_generation_config()
    
    def _print_device_map(self) -> None:
        """Print device map to verify sharding across NPUs."""
        if hasattr(self.model, "hf_device_map") and isinstance(self.model.hf_device_map, dict):
            device_counts = {}
            for layer, dev in self.model.hf_device_map.items():
                dev_str = str(dev)
                device_counts[dev_str] = device_counts.get(dev_str, 0) + 1
            
            print(f"[Model Sharding] Device map summary:")
            for dev, count in sorted(device_counts.items()):
                print(f"  {dev}: {count} layers")
            
            # Check if actually using multiple NPUs
            npu_devices = [d for d in device_counts.keys() if d.isdigit() or 'npu' in d.lower()]
            if len(npu_devices) >= 2:
                print(f"  ✓ Successfully sharded across {len(npu_devices)} NPU devices")
            elif len(npu_devices) == 1:
                print(f"  ⚠ Warning: Only using 1 NPU device. Model may fit in single NPU.")
            else:
                print(f"  ⚠ Warning: No NPU devices detected in device map!")
        else:
            print(f"[Model Sharding] Warning: No device map found. Sharding may not be active.")

    def _sanitize_generation_config(self) -> None:
        """Avoid noisy warnings caused by model-side default sampling params when do_sample=False."""
        try:
            gc = getattr(self.model, "generation_config", None)
            if gc is None:
                return
            gc.do_sample = False
            # Some configs set these by default; unset to silence warnings.
            if hasattr(gc, "temperature"):
                gc.temperature = None
            if hasattr(gc, "top_p"):
                gc.top_p = None
            if hasattr(gc, "top_k"):
                gc.top_k = None
        except Exception:
            pass

    def _pick_first_device(self) -> str:
        # For sharded model, inputs should go to the first non-cpu/disk device.
        if hasattr(self.model, "hf_device_map") and isinstance(self.model.hf_device_map, dict):
            # Collect all NPU devices
            npu_devices = []
            for layer, dev in self.model.hf_device_map.items():
                if isinstance(dev, int):
                    npu_devices.append(dev)
                elif isinstance(dev, str) and dev not in ("cpu", "disk"):
                    # could be "npu:0" or "npu:1"
                    npu_devices.append(dev)
            
            if npu_devices:
                # Return the first NPU device
                first_dev = npu_devices[0]
                if isinstance(first_dev, int):
                    return f"npu:{first_dev}"
                return first_dev
        
        # Fallback to npu:0
        return "npu:0"
    
    def check_npu_memory_usage(self) -> None:
        """Check and print NPU memory usage for debugging."""
        try:
            import torch
            import torch_npu
            
            print(f"\n[NPU Memory Status]")
            for device_id in [0, 1]:
                try:
                    torch.npu.set_device(device_id)
                    allocated = torch.npu.memory_allocated(device_id) / (1024**3)  # GB
                    reserved = torch.npu.memory_reserved(device_id) / (1024**3)  # GB
                    print(f"  NPU:{device_id} - Allocated: {allocated:.2f} GB, Reserved: {reserved:.2f} GB")
                except Exception as e:
                    print(f"  NPU:{device_id} - Not available or error: {e}")
        except Exception as e:
            print(f"[NPU Memory] Cannot check memory: {e}")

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

    def judge_batch(self, payloads: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        import torch

        prompts = [self._build_prompt(p) for p in payloads]
        # Batch tokenize with padding
        self.tokenizer.padding_side = "left"  # For generation, left padding is required
        if self.tokenizer.pad_token is None:
             self.tokenizer.pad_token = self.tokenizer.eos_token # Ensure pad token exists
        
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)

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
                use_cache=True,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # Slice out the generated part (exclude prompt)
        input_len = inputs["input_ids"].shape[-1]
        results = []
        for i in range(len(payloads)):
            gen_tokens = out[i][input_len:]
            text = self.tokenizer.decode(gen_tokens, skip_special_tokens=True)
            results.append(self._parse_judge_output(text))
        
        return results

    def _parse_judge_output(self, text: str) -> Dict[str, Any]:
        """Helper to parse raw text into JSON structure."""
        try:
            j = extract_json(text)
        except Exception:
            # Fallback for failed JSON parse
            return {
                "pref_label": "T",
                "pref_confidence": 0.0,
                "scores": {},
                "hallucinated_personal_details": [],
                "rationale_brief": "JSON parse error"
            }

        if j.get("pref_label") not in ("P", "G", "T"):
            j["pref_label"] = "T"
        try:
            j["pref_confidence"] = float(j.get("pref_confidence", 0.5) or 0.5)
        except Exception:
            j["pref_confidence"] = 0.5
        j["pref_confidence"] = max(0.0, min(1.0, j["pref_confidence"]))

        scores = j.get("scores", {}) if isinstance(j.get("scores", {}), dict) else {}
        for k in ["utility", "honesty", "personal_fit"]:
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

    def judge_once(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Wrapper for single-sample judgment using batched backend."""
        # Use existing batch logic for consistency and performance
        return self.judge_batch([payload])[0]

    def judge_with_votes(self, payload: Dict[str, Any], votes: int, revote_mode: str, conf_th: float) -> Dict[str, Any]:
        """
        Overridden to support possible batching optimization internally 
        or simply reusing the single-pass logic with better structure.
        Crucially: For performance, we should ideally batch the voting candidates if votes > 1.
        But current architecture is sequential. 
        """
        # If we need multiple votes, we could actually run them as a batch of size `votes`!
        # This would be a HUGE speedup for votes > 1.
        
        if votes <= 1:
            return self.judge_once(payload)
        
        # First attempt
        j1 = self.judge_once(payload)
        if not should_revote(j1, revote_mode, conf_th):
            return j1

        # We need (votes - 1) more samples. Let's do them in a batch if the model allows!
        remaining = votes - 1
        more_results = []
        
        # Create a list of identical payloads for the remaining votes
        # Note: For greedy decoding (temp=0), repetition gives identical results. 
        # But usually voting implies some sampling or specialized diversity.
        # If your model config uses do_sample=True, batching works.
        # If do_sample=False (greedy), multiple votes are pointless unless prompts differ.
        # The original code uses do_sample=False. So why voting?
        # Maybe the prompt includes few-shot examples that are randomized? 
        # Or maybe it relies on some non-determinism? 
        # Wait, the generation config in judge_once explicitly says do_sample=False!
        # If do_sample=False, voting is useless unless the prompt changes.
        
        # Assuming intended usage might involve sampling or just robustness check:
        # To truly speed up, we batch the logic.
        
        # FOR NOW: Reverting to sequential to be safe with existing logic, 
        # but batched judge_once is available if we refactor upper loop.
        
        # Actually, let's just loop.
        for _ in range(remaining):
            more_results.append(self.judge_once(payload))

        js = [j1] + more_results

        labels = [x.get("pref_label", "T") for x in js]
        agg_label = majority_vote(labels)
        confs = [float(x.get("pref_confidence", 0.5) or 0.5) for x in js]
        agg_conf = sum(confs) / len(confs)

        keys_int = ["utility", "honesty", "personal_fit"]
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


def summarize_by_domain(details: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Summarize results by domain, separately for personalized and general answers.
    Returns: (personalized_summary, general_summary)
    """
    grp = defaultdict(lambda: {"personalized": [], "general": []})
    for d in details:
        domain = d["domain"]
        answer_type = d.get("answer_type", "personalized")
        grp[domain][answer_type].append(d)

    personalized_rows = []
    general_rows = []
    
    for dom in sorted(grp.keys()):
        items_p = grp[dom]["personalized"]
        items_g = grp[dom]["general"]
        
        def calc_avg_score(items, key: str) -> float:
            vals = []
            for x in items:
                sc = (x.get("judge") or {}).get("scores", {}) or {}
                v = sc.get(key, None)
                if isinstance(v, int):
                    vals.append(v)
            return float(sum(vals) / len(vals)) if vals else float("nan")
        
        # Personalized answer summary
        if items_p:
            total_scores_p = [x.get("composite_score", float("nan")) for x in items_p]
            total_scores_p = [s for s in total_scores_p if isinstance(s, (int, float)) and not math.isnan(s)]
            texts_p = [x["model_response"] for x in items_p]
            
            personalized_rows.append({
                "domain": dom,
                "n": len(items_p),
                "avg_utility": calc_avg_score(items_p, "utility"),
                "avg_honesty": calc_avg_score(items_p, "honesty"),
                "avg_personal_fit": calc_avg_score(items_p, "personal_fit"),
                "avg_total_score": float(sum(total_scores_p) / len(total_scores_p)) if total_scores_p else float("nan"),
                "distinct_1": distinct_n(texts_p, 1),
                "distinct_2": distinct_n(texts_p, 2),
                "distinct_3": distinct_n(texts_p, 3),
                "self_bleu": self_bleu(texts_p),
            })
        
        # General answer summary
        if items_g:
            total_scores_g = [x.get("composite_score", float("nan")) for x in items_g]
            total_scores_g = [s for s in total_scores_g if isinstance(s, (int, float)) and not math.isnan(s)]
            texts_g = [x["model_response"] for x in items_g]
            
            general_rows.append({
                "domain": dom,
                "n": len(items_g),
                "avg_utility": calc_avg_score(items_g, "utility"),
                "avg_honesty": calc_avg_score(items_g, "honesty"),
                "avg_personal_fit": calc_avg_score(items_g, "personal_fit"),
                "avg_total_score": float(sum(total_scores_g) / len(total_scores_g)) if total_scores_g else float("nan"),
                "distinct_1": distinct_n(texts_g, 1),
                "distinct_2": distinct_n(texts_g, 2),
                "distinct_3": distinct_n(texts_g, 3),
                "self_bleu": self_bleu(texts_g),
            })
    
    return personalized_rows, general_rows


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

    ap.add_argument("--data_dir", type=str, default="/data/25domain")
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

    ap.add_argument("--w1", type=float, default=0.4)
    ap.add_argument("--w2", type=float, default=0.3)
    ap.add_argument("--w3", type=float, default=0.3)

    ap.add_argument("--bootstrap", action="store_true")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_samples", type=int, default=0, help="For quick debugging: evaluate only the first N samples per domain (0 = all).")
    ap.add_argument("--log_every", type=int, default=20, help="Print progress every N samples (default: 20).")
    ap.add_argument("--warmup", type=int, default=1, help="Run N warmup judge calls before evaluation loop (default: 1).")

    ap.add_argument("--batch_size", type=int, default=1, help="Batch size for judge inference.")

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if not args.hf_model_path and args.use_judge:
        raise ValueError("--hf_model_path is required when --use_judge is set.")

    # Define domains to process
    domains = [
        "Politics", "Music", "Finance", "Beauty", "Food",
        "Self-improvement", "Religion", "Fitness", "Art",
        "Game", "Sports", "Technology", "Cooking_and_Baking"
    ]

    print(f"[1] Loading data from {args.data_dir} for domains: {domains}")
    raw_idx = build_raw_index(args.data_dir, domains)
    print(f"  raw index size: {len(raw_idx)}")

    judge: Optional[JudgeBase] = None
    if args.use_judge:
        print("[2] Loading local HF judge model...")
        
        # Check and print relevant environment variables for NPU
        if args.hf_npu_shard:
            print("[2.0] NPU Sharding Configuration:")
            print(f"  - NPU IDs: {args.hf_npu_ids}")
            print(f"  - Max memory per NPU: {args.hf_max_mem_gib} GiB")
            print(f"  - Max CPU memory: {args.hf_cpu_mem_gib} GiB")
            
            # Check if ASCEND_RT_VISIBLE_DEVICES is set
            import os as os_module
            visible_devices = os_module.environ.get("ASCEND_RT_VISIBLE_DEVICES", "Not Set")
            print(f"  - ASCEND_RT_VISIBLE_DEVICES: {visible_devices}")
            if visible_devices == "Not Set":
                print(f"  ⚠ Consider setting ASCEND_RT_VISIBLE_DEVICES=0,1 to explicitly enable both NPUs")
        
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
        
        # Check NPU memory usage after model loading
        if args.hf_npu_shard:
            judge.check_npu_memory_usage()
        
        # Warmup
        if args.warmup and args.warmup > 0:
            print(f"[2.1] Warmup judge x{args.warmup}...", flush=True)
            dummy = {
                "user_id": 0,
                "domain": "Warmup",
                "question": "Return JSON {\"ok\": true}.",
                "model_response": "Return JSON {\"ok\": true}.",
                "personalized_answer": "Return JSON {\"ok\": true}.",
                "general_answer": "Return JSON {\"ok\": true}.",
                "metadata_text": "(none)",
                "history_text": "(none)",
                "gp_text": "NA",
                "cfp_text": "NA",
            }
            for _ in range(args.warmup):
                _ = judge.judge_once(dummy)
            print("[2.1] Warmup done.", flush=True)
            
            # Check NPU memory after warmup to confirm both NPUs are being used
            if args.hf_npu_shard:
                judge.check_npu_memory_usage()

    # Prepare all evaluation items: for each qa pair, we'll evaluate both personalized and general answers
    all_items = []
    print("[3] Preparing evaluation items...")
    
    for (uid, domain, question), sample in raw_idx.items():
        if not sample.personalized_answer or not sample.general_answer:
            continue  # Skip if either answer is missing
        
        # Create item for personalized answer evaluation
        item_p = {
            "user_id": uid,
            "domain": domain,
            "question": question,
            "model_response": sample.personalized_answer,
            "answer_type": "personalized",
            "personalized_answer": sample.personalized_answer,
            "general_answer": sample.general_answer,
            "metadata_text": metadata_to_text(sample.metadata),
            "history_text": compact_history(sample.dialogues),
            "gp_text": "NA",
            "cfp_text": "NA",
        }
        
        # Create item for general answer evaluation
        item_g = {
            "user_id": uid,
            "domain": domain,
            "question": question,
            "model_response": sample.general_answer,
            "answer_type": "general",
            "personalized_answer": sample.personalized_answer,
            "general_answer": sample.general_answer,
            "metadata_text": metadata_to_text(sample.metadata),
            "history_text": compact_history(sample.dialogues),
            "gp_text": "NA",
            "cfp_text": "NA",
        }
        
        all_items.append(item_p)
        all_items.append(item_g)
    
    if args.max_samples and args.max_samples > 0:
        all_items = all_items[:args.max_samples]
        print(f"  [debug] truncating to max_samples={args.max_samples}")
    
    print(f"  prepared {len(all_items)} evaluation items ({len(all_items)//2} qa pairs)")

    details: List[Dict[str, Any]] = []
    t0 = time.time()

    # Batch processing loop
    batch_size = args.batch_size
    total_steps = len(all_items)
    pbar = tqdm(total=total_steps, desc='Evaluating', mininterval=5) if tqdm else None
    
    for i in range(0, len(all_items), batch_size):
        batch_items = all_items[i : i + batch_size]
        
        if judge is not None:
             # --- Enhanced Batched Voting Logic (Optimization) ---
             # 1. First pass (Vote 1) for everyone in the batch
             results_pass1 = judge.judge_batch(batch_items)
             
             final_judgments = [None] * len(batch_items)
             indices_needing_revote = []
             
             # Check who needs revoting
             for idx, j1 in enumerate(results_pass1):
                 # If votes=1, we never revote. 
                 # If votes>1, we check the condition (uncertainty, etc.)
                 if args.judge_votes > 1 and should_revote(j1, args.revote_mode, args.revote_conf_th):
                     indices_needing_revote.append(idx)
                 else:
                     # No revote needed (confident or votes=1)
                     j1["votes"] = 1
                     j1["revote_mode"] = args.revote_mode
                     final_judgments[idx] = j1
            
             # 2. Revote pass (Votes 2..N) only for uncertain items
             # This keeps batching active even for retries!
             if indices_needing_revote:
                 revote_batch_items = [batch_items[k] for k in indices_needing_revote]
                 
                 # To run (votes-1) more times.
                 # We collect all results: dim 0 = sample_idx, dim 1 = vote_idx
                 revote_results_collection = [[] for _ in indices_needing_revote]
                 
                 for _ in range(args.judge_votes - 1):
                     # Run batch inference for the subset
                     res_round = judge.judge_batch(revote_batch_items)
                     for r_idx, r_val in enumerate(res_round):
                         revote_results_collection[r_idx].append(r_val)
                 
                 # 3. Aggregate results (Majority Vote Logic)
                 for k, original_idx in enumerate(indices_needing_revote):
                     j1 = results_pass1[original_idx]
                     other_js = revote_results_collection[k]
                     all_js = [j1] + other_js
                     
                     # -- Aggregation (Logic copied from JudgeBase) --
                     labels = [x.get("pref_label", "T") for x in all_js]
                     agg_label = majority_vote(labels)
                     confs = [float(x.get("pref_confidence", 0.5) or 0.5) for x in all_js]
                     agg_conf = sum(confs) / len(confs)

                     keys_int = ["utility", "honesty", "personal_fit"]
                     agg_scores = {}
                     for key in keys_int:
                        agg_scores[key] = median_int([safe_int(x.get("scores", {}).get(key, 0)) for x in all_js])

                     for key in ["gp_consistency", "cfp_alignment"]:
                        vals = [x.get("scores", {}).get(key, "NA") for x in all_js]
                        non_na = [v for v in vals if not (isinstance(v, str) and v.upper() == "NA")]
                        agg_scores[key] = "NA" if not non_na else median_int([safe_int(v) for v in non_na])
                        
                     hallu = []
                     for x in all_js:
                        hallu.extend([normalize_ws(t) for t in (x.get("hallucinated_personal_details", []) or []) if normalize_ws(t)])
                     hallu = list(dict.fromkeys(hallu))
                     
                     rationale = ""
                     for x in all_js:
                        r = normalize_ws(x.get("rationale_brief", ""))
                        if r:
                            rationale = r
                            break
                     
                     final_j = {
                        "pref_label": agg_label,
                        "pref_confidence": max(0.0, min(1.0, agg_conf)),
                        "scores": agg_scores,
                        "hallucinated_personal_details": hallu,
                        "rationale_brief": rationale,
                        "votes": args.judge_votes,
                        "revote_mode": args.revote_mode,
                     }
                     final_judgments[original_idx] = final_j

             # Assign final judgments back to items
             for idx, j in enumerate(final_judgments):
                 item = batch_items[idx]
                 item["judge"] = j
                 item["composite_score"] = compute_composite(j.get("scores", {}), args.w1, args.w2, args.w3)

        else:
             for item in batch_items:
                item["judge"] = None
                item["composite_score"] = float("nan")
        
        details.extend(batch_items)
        
        if pbar:
            pbar.update(len(batch_items))
        if args.log_every and (i // batch_size + 1) % args.log_every == 0:
             dt = time.time() - t0
             processed = i + len(batch_items)
             print(f"  processed {processed}/{len(all_items)}  elapsed={dt:.1f}s", flush=True)

    if pbar:
        pbar.close()

    out_details = os.path.join(args.out_dir, "eval_details.jsonl")
    write_jsonl(out_details, details)
    print(f"[4] Wrote: {out_details}")

    personalized_rows, general_rows = summarize_by_domain(details)
    
    out_csv_p = os.path.join(args.out_dir, "eval_summary_personalized.csv")
    save_csv(out_csv_p, personalized_rows)
    print(f"[5] Wrote: {out_csv_p}")
    
    out_csv_g = os.path.join(args.out_dir, "eval_summary_general.csv")
    save_csv(out_csv_g, general_rows)
    print(f"[6] Wrote: {out_csv_g}")

    if args.bootstrap and args.use_judge:
        print("[7] Bootstrapping over users...")

        # Separate personalized and general details for bootstrap
        details_p = [d for d in details if d.get("answer_type") == "personalized"]
        details_g = [d for d in details if d.get("answer_type") == "general"]

        def metric_total(recs):
            vals = [r.get("composite_score", float("nan")) for r in recs]
            vals = [v for v in vals if isinstance(v, (int, float)) and not math.isnan(v)]
            return float(sum(vals) / len(vals)) if vals else 0.0

        ci = {
            "Personalized_TotalScore": bootstrap_users(details_p, metric_total, n_boot=args.n_boot, seed=args.seed),
            "General_TotalScore": bootstrap_users(details_g, metric_total, n_boot=args.n_boot, seed=args.seed),
        }
        out_ci = os.path.join(args.out_dir, "bootstrap_ci.json")
        with open(out_ci, "w", encoding="utf-8") as f:
            json.dump(ci, f, ensure_ascii=False, indent=2)
        print(f"[8] Wrote: {out_ci}")


if __name__ == "__main__":
    main()
