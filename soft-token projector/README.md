# UrbanGPT Domain-Personalized Model – Technical Memo

**Date**: 2026-01-18  
**Version**: V3.0 (GNN-Embeddings-Alignment)  
**Status**: Stage 1 Training (Running)

## 1. Project Overview

This project aims to equip a general-purpose large language model (Llama-3-8B) with **domain-specific personalization capabilities** for conversational tasks.  
Unlike conventional fine-tuning, we adopt an **Explicit Feature Injection** paradigm:  

We pre-extract a **256-dimensional, highly condensed domain representation** using a Heterogeneous Graph Neural Network (HeteroGNN). This representation is then mapped by a lightweight adapter into soft tokens that **guide the LLM—while keeping its parameters frozen—to generate responses aligned with the target domain’s style, pragmatic conventions, and knowledge distribution**.

---

## 2. System Architecture

### 2.1 Overall Data Flow

```mermaid
graph LR
    A[Domain GNN Features\n(256-dim)] -->|Adapter| B(Soft Token\nEmbedding)
    B --> C[Input Sequence Construction]
    D[User Query] --> C
    C -->|concatenate| E[Llama-3 LLM]
    E -->|Generation| F[Personalized Response]
```

### 2.2 Input Feature Specification (The 256-dim GNN Vector)

The current input embedding is loaded from `newGraph/domain_embeddings_paper_kw.pt`—a dense vector fusing multi-faceted domain signals:

- **Explicit Knowledge**: Top 128 domain-specific keywords  
- **Statistical Distributions**:  
  - Entity density & distribution across 15 entity types  
  - Distribution over 15 intent categories  
- **User Profile Signals**:  
  - Distribution of user questions across 10 categories  
  - 8 personalized interaction patterns (e.g., preference strength, feedback frequency)  
- **Linguistic Style Cues**:  
  - 10 linguistic statistics (e.g., rare word ratio, Topic Entropy, Relation Entropy)

### 2.3 Model Components

| Component | Type | #Params | Status | Description |
|:---|:---|:---|:---|:---|
| **Domain Encoder** | MLP + Self-Attention | ~1M | **Trainable** | `MultiDomainAttentionEncoder`. Maps `[B, K, 256]` → `[B, 512]`. Uses attention to dynamically fuse features from *K* similar domains. |
| **Domain Projector** | Linear Layer | ~2M | **Trainable** | `Linear(512 → 4096)`. Projects encoded features into Llama-3’s hidden dimension space. |
| **Backbone** | Llama-3-8B-Instruct | ~8B | **Frozen** | Base LLM. Parameters are frozen; provides language understanding and generation capacity only. |

---

## 3. Training Strategy: Stage 1 (Feature Alignment)

Current experiment: **Stage 1 V3**

### 3.1 Training Objective

**Modal Alignment**: Train the adapter to act as a “translator” that converts the 256-d numerical GNN embedding into a semantic soft token that the LLM can interpret and condition on.

### 3.2 Key Hyperparameters

- **Base Model**: `meta-llama/Meta-Llama-3-8B-Instruct`  
- **Precision**: `bf16` (Brain Floating Point 16)  
- **Learning Rate**: `1e-3` (with 3% warmup)  
- **Optimizer**: `adamw_torch`  
- **Epochs**: 5  
- **Batch Size**: 16 (`per_device_train_batch_size=4`, gradient accumulation steps=4)  
- **Learning Rate Scheduler**: Cosine decay  
- **K-Nearest Neighbors**: `K=3`  
  > During training, the model fuses the target domain’s embedding with the **two most similar neighboring domains** to improve robustness and generalization.
### 3.3 Prompt Engineering

To maximize utilization of the GNN-derived features, we inject an explicit instruction into the system prompt:

> "Analyze the **domain keywords**, **entity-intent distributions**, **pragmatic styles**, and **personalization patterns** encoded in the special token to generate a response tailored to the {domain_name} domain."

This primes the frozen LLM to attend to and interpret the semantic information carried by the injected soft tokens.

### 3.4 Loss Calculation

- Uses standard **Causal Language Modeling (CLM)** loss.
- **Data Masking**: Loss is computed **only over the Assistant’s response tokens**.  
  User inputs and special tokens (including the injected soft tokens) are masked with `IGNORE_INDEX` (`-100`) to prevent gradient updates from non-target segments.

---

## 4. File & Code Index

### Core Scripts
- `domain_personalization/train_multidomain.py`: Main training entrypoint. Handles model loading, data processing, and Trainer configuration.  
  - *Key updates*:  
    - Adapted loading logic for the new `.pt` embedding format.  
    - Enhanced prompt templating with dynamic domain placeholders.  
    - Added compatibility for embedding files with dict keys like `['domains', 'z', ...]`.
- `domain_personalization/train_stage1_multidomain_v3.sh`: **The current launch script**. Points to the updated feature file: `newGraph/domain_embeddings_paper_kw.pt`.
- `domain_personalization/MultiDomain_Encoder.py`: Defines the adapter architecture (`MultiDomainAttentionEncoder` + projector).

### Data Paths
- **Training Data**: `training_data/conversations.json` (contains query–response pairs across domains)  
- **Domain Embeddings**: `newGraph/domain_embeddings_paper_kw.pt` (the core GNN-generated asset)

---

## 5. Experiment Run Guide

### Launch Stage 1 Training

Simply execute the provided shell script:

```bash
bash domain_personalization/train_stage1_multidomain_v3.sh
```
### Monitoring Metrics

1. **Loss**:  
   - Initial loss is typically around **9.0**.  
   - Under normal training dynamics, it should drop **below 2.0 within the first 100 steps**—indicating successful alignment between GNN features and LLM semantic space.

2. **Training Ratio**:  
   - Expected to be **40%–60%**, representing the proportion of tokens in the context that belong to the Assistant’s response (i.e., the portion contributing to the loss).  
   - A ratio outside this range may indicate data formatting issues or imbalanced conversation lengths.

---

## 6. Stage 2 Training Configuration

After Stage 1 converges, we proceed to **Stage 2**: full fine-tuning (or LoRA-based adaptation) to further specialize the model while preserving domain-aware soft-token guidance.

A dedicated launch script for Stage 2 (compatible with V3 embeddings) is ready:  
`domain_personalization/train_stage2_multidomain_lora_v3.sh`

### 6.1 Launch Command
```bash
bash domain_personalization/train_stage2_multidomain_lora_v3.sh
```
### 6.2 Key Updates (continued)

1. **Automatic Warm Start**:  
   The script automatically loads the Stage 1 adapter weights from:  
   `multidomain_adapter_stage1_llama_v3/multidomain_adapter.bin`

2. **Feature Consistency**:  
   Uses the **same GNN embedding file** as Stage 1:  
   `newGraph/domain_embeddings_paper_kw.pt`

3. **LoRA Integration**:  
   - Enables `lora_enable=True`  
   - Sets `tune_domain_adapter=False`  
     > *Implementation note*: The training logic internally switches to a **joint adaptation mode**, where LoRA parameters are actively trained while the Stage 1 domain adapter remains frozen—preserving the aligned feature-to-token mapping while allowing the backbone to adapt via low-rank updates.

---

## 7. Model Usage Guide

### 7.1 Using the Stage 1 Model

The output of Stage 1 is **only the adapter weights** (`multidomain_adapter.bin`). 
**code example:**
```python

model = LlamaForCausalLM.from_pretrained(BASE_MODEL_PATH)

model.domain_encoder = ...
model.domain_projector = ...

adapter_state = torch.load("checkpoints/multidomain_adapter_stage1_llama_v3/multidomain_adapter.bin")
model.load_state_dict(adapter_state, strict=False)
```
**Use Case**:  
Primarily for **ablation studies and alignment validation**.  Generated responses will be **guided but not fully personalized**—the LLM “sees” the domain signal but cannot adjust its internal representations, so outputs may still reflect generic Llama-3 style with mild domain bias.

## 7.2 Using the Stage 2 Model

The Stage 2 checkpoint contains **both**:
- The frozen (or optionally fine-tuned) **Stage 1 adapter**
- The trained **LoRA weights** for the LLM backbone

**code example:**
```python
from peft import PeftModel
model = LlamaForCausalLM.from_pretrained(BASE_MODEL_PATH)

model = PeftModel.from_pretrained(model, "checkpoints/multidomain_lora_stage2_llama_v3")

adapter_state = torch.load("checkpoints/multidomain_lora_stage2_llama_v3/multidomain_adapter.bin")

model.base_model.model.domain_encoder = ...
model.base_model.model.domain_projector = ...
model.base_model.model.domain_encoder.load_state_dict(adapter_state['domain_encoder'])
```

