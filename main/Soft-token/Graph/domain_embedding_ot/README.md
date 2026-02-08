# Domain Embedding (Multi-View) — Reliability-Calibrated Probabilistic Graph + Sparse Attention + OT Barycenter + HSIC

This directory provides a **production-ready engineering scaffold**—designed for both immediate deployment and future paper writing—to learn a 256-dimensional embedding for each domain.

> **Prerequisite**: You already have per-domain analysis results in JSON format (covering entity, intent, personalization, question style, and statistics), or you can generate them using your own upstream analysis scripts.

---

## 1. Our Data Structure (Two Input Sources)

### A) “Domain Statistical Analysis Results” (Recommended Input)
Assume the following directory structure (compatible with `gather_features_gpu.py`):

```
Analyse/
  entity_analysis/<domain>_entity_analysis.json
  intent_analysis/<domain>_intent_analysis.json
  personalization_analysis/<domain>_personalization_analysis.json
  question_style_analysis/<domain>_question_style_analysis.json
  stats/<domain>_stats_features.json
```
Fields from your example (e.g., Electronics JSON) should appear in the corresponding files.

### B) Raw Dialogue Data (Optional)
If you only have raw conversations in `./data/25domain/{domain}.jsonl`, with each line like:

```json
{"user_id": 16, "dialogues": [{"dialogue_id": 658, "conversation": [{"speaker":"user","text":"..."}, ...]}]}
```

Then you must first run an upstream analysis pipeline (NER, intent detection, question typing, personalization extraction, linguistic profiling, topic modeling, keyword extraction).
This module does not enforce a specific upstream implementation but includes support for keyword encoding and downstream GNN training.
## 2. Are 10 Keywords Enough?

**Yes—they are sufficient**, especially because:
- At the domain level, semantic centers are often distinguishable with just ~10 keywords,
- You have only ~20 domains,
- And keyword information is fused with multiple statistical views.

However, if you aim for:
- **Greater robustness** (to reduce variance from noisy or偶然 keywords),
- **Stronger semantic transfer capability** (for more stable similarity-based domain retrieval),

We recommend expanding `top_keywords` to **20–50**:
- **20**: Adds negligible computational cost but significantly improves stability.
- **50**: Enables fine-grained modeling of the “keyword semantic view” (e.g., weighted pooling, multi-granularity encoding).

The current implementation defaults to **10**, but it supports storing more keywords in your `stats` JSON file—the script will automatically take the top `--kw_topk` entries.

## 3. What We Ultimately Learn

- For each domain *i*, output an embedding: `z_i ∈ ℝ²⁵⁶`
- While preserving:
  - **Multi-view structural fidelity** (faithful intra-view geometry),
  - **Cross-view consistency** (aligned representations via contrastive learning),
  - **View complementarity** (redundancy minimized via HSIC),
  - **Interpretability** (through sparse attention weights, reliability scores, and probabilistic edge strengths).

## 4. Code Structure (Purpose of Each Script)

This directory is organized into three main scripts:

### 1) `01_build_views.py`
- Reads JSON files from `Analyse/`
- Applies numerical transformations per view (CLR, logit, log1p, robust scaling)
- Computes per-domain, per-view **reliability score** `r_i^(v)` based on sample size and a proxy for posterior uncertainty
- Constructs the **keyword semantic view**: SBERT encoding → PCA down to 32 dimensions
- **Output**: `views.pt` (contains features, reliability scores, sample counts, and `domain_names`)

### 2) `02_build_prob_graph.py`
- Computes pairwise distances within each view:
  - **Distributional views** (entity/intent/question type): Jensen-Shannon (JS) divergence
  - **Continuous views** (personalization/linguistic/topic/keyword32): cosine distance
  - *(Optional)*: Project view embeddings onto a probability simplex and use **Sinkhorn divergence** (Optimal Transport)
- Defines **edge probability** by coupling distance and reliability:

  `Pi_ij^(v) = sigmoid(a_v - b_v * d_ij^(v) + c_v * log(r_i r_j))`

- **Output**: `graphs.pt` (a list of edge probability matrices `Pi`—one per view)

### 3) `03_train_mv_ot_gnn.py`
- Implements a **multi-view, multi-relational GNN**
- Uses **reliability-tempered sparse attention** (via `entmax` or `sparsemax`)
- Fuses views using an **entropic Optimal Transport (OT) barycenter**
- **Training objectives**:
- **Structural fidelity**: Bernoulli link prediction likelihood using `Pi`
- **Cross-view alignment**: InfoNCE loss between view-specific embeddings `z_i^(v)` and the fused embedding `z_i`
- **Collapse prevention**: VICReg regularization (preserves variance and reduces feature covariance)
- **Redundancy reduction**: Minimize HSIC (Hilbert-Schmidt Independence Criterion) across views
- **Output**: `domain_embeddings.pt`

## 5. Environment & Resources

### 5.1 Python Dependencies
- Python 3.10+
- PyTorch 2.1+
- numpy, scipy
- sentence-transformers (for keyword semantic encoding)
- scikit-learn (for PCA)
- tqdm
- *(Optional)* entmax (if not installed, falls back to built-in sparsemax)

Install (add `sudo` if required by your system):

```bash
sudo pip install -U torch numpy scipy scikit-learn tqdm sentence-transformers entmax
```

### 5.2 CPU or GPU?

- **CPU is sufficient**: With only ~20 domains, the graph is tiny and training a small GNN incurs very low computational cost.
- **GPU is recommended** if:
  - You scale to 100+ domains,
  - Or use a large number of OT/Sinkhorn iterations (which benefit from parallelization).

Keyword encoding (via SBERT) runs well on CPU; a GPU will accelerate it but is not required.

### 5.3 Required Models

- The keyword semantic view defaults to `sentence-transformers/all-MiniLM-L6-v2`—a lightweight, CPU-friendly model.
- If you're running on a cluster, we recommend caching the model locally (e.g., in your Hugging Face cache directory) to avoid repeated downloads.

## 6. Quick Start

```bash

python 01_build_views.py --analyse_dir Analyse --out views.pt --kw_model sentence-transformers/all-MiniLM-L6-v2 --kw_topk 10


python 02_build_prob_graph.py --views_pt views.pt --out graphs.pt --use_ot 0


python 03_train_mv_ot_gnn.py --views_pt views.pt --graphs_pt graphs.pt --out domain_embeddings.pt --epochs 2000
```

