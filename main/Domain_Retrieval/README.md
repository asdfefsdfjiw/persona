# Domain Retrieval Module for Cross-Domain Personalization

This module implements the **Missing-aware Multi-view Consistency Graph Retrieval (MAMR)** system. Its primary goal is to address the cold-start problem (Zero-shot & Few-shot) in cross-domain LLM personalization by retrieving and fusing domain knowledge from source domains.

---

## 1. Core Architecture Design

### 1.1 The Challenge
When a user target domain arrives, we often face two scenarios:
*   **Zero-shot**: We only have the user's query/input (No history, no statistical features).
*   **Few-shot**: We have a handful (e.g., 5) of historical interactions.

Standard retrieval fails because statistical features (Entity distribution, Intent distribution) are noisy or missing in these scenarios. We cannot simply concatenate features.

### 1.2 Our Solution: Missing-aware Graph Insertion
We treat the domain retrieval as a dynamic graph learning problem with **Confidence-aware Multi-view Fusion**.

#### A. Multi-view Feature Decoupling
We decompose a domain $D$ into 4 heterogeneous views:
1.  **Topic View ($v_{topic}$)**: Semantic embedding (SBERT) of domain name/description or user query. **Always Available & High Confidence.**
2.  **Entity View ($v_{ent}$)**: Distribution of 15+ coarse entity types.
3.  **Intent View ($v_{int}$)**: Distribution of user intents.
4.  **Style View ($v_{style}$)**: Distribution of question types and personalization styles.

#### B. Dynamic Confidence Mechanism
For a target domain with $n$ samples, the confidence weight $\beta$ for statistical views is:
$$ \beta_{stat} = \frac{n}{n + \tau} \quad (\tau=10) $$
*   **Zero-shot ($n=0$)**: $\beta_{stat} \approx 0$. The model automatically degenerates to **Pure Semantic Retrieval**.
*   **Few-shot ($n=5$)**: $\beta_{stat} \approx 0.33$. The model smoothly blends statistical evidence with semantic knowledge.

#### C. Model: Graph Convolutional Network (GCN)
We train a 2-layer GCN on the 20 source domains to learn a robust Metric Space Embedding ($Z$).
*   **Loss Function**: Reconstruction Loss (MSE) + **Contrastive Consistency Loss**.
*   The contrastive loss forces the final embedding $Z$ to align with high-confidence views, ensuring robustness against missing views.

---

## 2. File Structure & Functionalities

*   **`config.py`**: Global configuration. Defines feature dimensions, paths to 25 domains, and split (20 Source / 5 Target).
*   **`domain_descriptions.py`**: Contains textual descriptions for all 20 source domains. Used to generate the Ground Truth "Topic" features via SBERT.
*   **`data_processor.py`**:
    *   Reads analysis JSONs from `Soft-token/Graph/`.
    *   Normalizes distributions and builds feature tensors.
    *   **Crucial**: Automatically filters out the 5 Target Domains to prevent data leakage.
*   **`model.py`**:
    *   `MultiViewGraphRetriever`: The GCN model with 4 independent view encoders.
*   **`train.py`**:
    *   Trains the GCN on 20 Source Domains.
    *   Saves `graph_retriever.pth` (Model weights) and `train_domain_data.pt` (Source node features).
*   **`online_analyzer.py`**:
    *   **Unified Real-time Analyzer**.
    *   Uses `Meta-Llama-3-8B-Instruct` (or other LLMs) to extract Entity, Intent, and Style distributions from raw text inputs (Few-shot samples).
    *   Replaces pre-computed analysis files for the Target domain.
*   **`run_experiment.py`**:
    *   **The Main Controller**.
    *   Runs the full pipeline:
        1.  **Online Analysis**: Extracts features from Zero-shot query or Few-shot samples using the NPU.
        2.  **Retrieval**: Computes similarity using the trained GCN embeddings.
        3.  **Fusion**: Fuses Source Domain embeddings (256-dim) via Attention Softmax.
    *   Generates detailed intermediate logs and final fused tokens.

---

## 3. How to Run the Experiment

### Step 1: Prepare Data
Ensure you have the source domain analysis data.
Run the processor to package source features:
```bash
python data_processor.py
```
*Output: `processed_multiview_data.pt`*

### Step 2: Train the Retriever
Train the GCN model on the 20 source domains.
```bash
python train.py
```
*Output: `saved_models/graph_retriever.pth` and `saved_models/train_domain_data.pt`*

### Step 3: Run Zero/Few-shot Inference
Execute the migration experiment on the Target Domains. This now uses **Real-time NPU Inference** for analysis.
```bash
python run_experiment.py
```
*   **Process**:
    1.  **Online Analysis**: For a target domain (e.g., Politics), the script reads raw examples from `data/25domain/Politics.jsonl`.
    2.  **LLM Extraction**: It invokes the local LLM (`online_analyzer.py`) to extract statistical distributions (Style, Entity, Intent).
    3.  **Retrieval**: Matches these extracted features against the semantic space of the 20 source domains.
    4.  **Generates**: `Politics_5shot_fused.pt`, etc.

### Step 4: Use the Output
The script generates `.pt` files in `experiment_results/`. These are the Soft Tokens ready for your Soft Token Generator.

---

## 4. Key Implementation Details

### Zero-shor Logic
*   **Topic**: Embedding of the **User's specific question**.
*   **Stats**: All zeros.
*   **Graph**: Connects to source domains based purely on Semantic Similarity (SBERT).

### Few-shot Logic
*   **Topic**: Embedding of the **Target Domain Description** (General Knowledge).
*   **Stats**: Normalized distributions from $k$ samples.
*   **Graph**: Connects based on a weighted mixture of Semantics + Entity Overlap + Intent Similarity.

### Fusion Strategy
We use **Attention-weighted Sum**:
$$ Z_{target} = \sum_{i \in TopK} \text{Softmax}(Score_i) \cdot Z_{source\_i} $$
This ensures the fused knowledge representation is dominated by the most relevant source domains while benefiting from diverse perspectives.
