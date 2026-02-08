# Stage 1 Training Pipeline Upgrade: 256-dim GNN Embeddings

This directory contains the upgraded training pipeline for Stage 1, transitioning from 37-dim statistical features to 256-dim GNN-derived latent embeddings.

## 1. Key Changes

*   **Architecture**:
    *   Input Dimension: Increased from 37 to 256.
    *   Encoder: `MultiDomainAttentionEncoder` now processes abstract latent vectors.
    *   Input Format: Loads `.pt` tensors directly (CosSim Neighbor Lookup) instead of `.pkl` dictionaries.

*   **Data Processing**:
    *   Target: QA pairs only (Question -> Personalized Answer).
    *   Format: Flattened JSON list with `<DOMAIN_FEATURE>` placeholder.
    *   Prompt: Updated to "Analyze the entity, intent, and personalization characteristics encoded in the special token..." (Abstract Prompt).

## 2. Updated Files

| File | Status | Description |
| :--- | :--- | :--- |
| `preprocess_stage1_data_v2.py` | **New** | Extracts QA pairs from source JSONL files. |
| `train_multidomain.py` | **Updated** | Supports `.pt` loading, on-the-fly neighbor lookup, and 256-dim inputs. |
| `train_stage1_multidomain_v2.sh` | **New** | Execution script for Stage 1 training (NPU optimized). |
| `MultiDomain_Encoder.py` | **Updated** | Default dims set to 256. |
| `MultiDomain_Llama.py` | **Updated** | Default config set to 256. |

## 3. Prerequisite: Generate GNN Embeddings

Before training, you must have the GNN embeddings file: `domain_embeddings_256.pt`.

**Steps to generate:**
1.  Run feature aggregation (if not done): `python Graph/gather_features_gpu.py` (produces `domain_graph_data.pt` equivalent).
2.  Run GNN training: `python Graph/train_domain_gnn_gpu.py`
    *   Output: `domain_personalization/Graph/domain_embeddings_256.pt`

## 4. How to Run Training

1.  **Prepare Data**:
    ```bash
    python domain_personalization/preprocess_stage1_data_v2.py \
        --input_dir d:\Wangxf\UrbanGPT\domain_personalization \
        --output_file d:\Wangxf\UrbanGPT\training_data\stage1_training_data_qa_only.json
    ```

2.  **Verify/Generate Embeddings**:
    Ensure `d:\Wangxf\UrbanGPT\domain_personalization\Graph\domain_embeddings_256.pt` exists.

3.  **Launch Training**:
    ```bash
    bash domain_personalization/train_stage1_multidomain_v2.sh
    ```

## 5. Troubleshooting

*   **Shape Mismatch**: If you see errors about `mat1 and mat2 shapes cannot be multiplied`, ensure `domain_hidden_size` in `MultiDomain_Llama.py` matches the dimension of your `.pt` file (should be 256).
*   **Prompt KeyErrors**: If the dataloader complains about missing keys, ensure your JSON input has `conversations` with `from` and `value`.
