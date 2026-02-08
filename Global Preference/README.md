# Global Preference Learning via GRPO (Ascend NPU Version)

this project is designed for the Huawei Ascend NPU environment and aims to train a Global Preference Extractor using the **GRPO (Group Relative Policy Optimization)** The model analyzes users' historical interaction data across multiple domains to generate a domain-agnostic, universal summary $z$ that captures only the user's core preferences (Core Dataset Preference), thereby enhancing the personalization capabilities of downstream LLMs across diverse domains.

## 1. Core Functionality and Architecture

### 1.1 Experimental Objective
- **input**: User's historical dialogue records across various domains (e.g., movies, books, animals)($h$).
- **output**: A domain-agnostic global preference summary reflecting the user’s core values. ($z$)。
- **Optimization Objectives**:
    1.  **Utility**: $z$ should help downstream models accurately predict personalized user responses.
    2.  **Domain Agnosticism**: $z$ must avoid domain-specific entities (e.g., specific movie titles) and exhibit high entropy.
    3.  **Stability**: $z$ should reflect long-term, consistent user preferences rather than short-term fluctuations.

### 1.2 Key Technologies
- **Base Model**: Meta-Llama-3-8B-Instruct (FP32 Precision for NPU Stability).
- **Update Strategy**: The Policy Model is fine-tuned efficiently via LoRA (Low-Rank Adaptation), with base model parameters frozen.
- **Algorithm**: GRPO (Group Relative Policy Optimization). For each user history, 
$K$ candidate summaries are sampled, and policy updates are performed based on relative advantages—no separate Value Network is required.
- **Dynamic LODO**: Dynamic Leave-One-Domain-Out validation. During training, specific test domains (e.g., Politics, Music) are automatically excluded.
- **Supervised Contrastive Domain Classifier**: A pre-trained domain classifier used during GRPO training to compute the Domain Reward (via entropy), ensuring summaries remain domain-neutral.

---
## 2. Code File Overview (`src/`)

| Filename | Description |
| :--- | :--- |
| **`pretrain_domain_clf.py`** | **Step 0: Pre-train the domain classifier**.<br>Trains a DistilBERT model using Supervised Contrastive Loss. Inputs include user dialogues and QA data to distinguish among 25 domains. This classifier is later used to compute the Domain Reward. |
| **`data.py`** | **Step 1: GRPO data loading**.<br>1. Scans all `.jsonl` files in the `25domain/` folder.<br>2. Parses user `dialogues` to extract full interaction histories.<br>3. Splits history into **History A** (prompt input) and **History B** (reward reference).<br>4. Extracts `qa` fields containing Query, Personalized Answer (positive sample), and General Answer (negative sample). |
| **`models.py`** | **Model definitions**.<br>1. `GlobalPreferenceExtractor`: Wraps Llama-3 + LoRA, supporting `generate` and `compute_log_probs`.<br>2. `DownstreamLLM`: Wraps the base model to compute Utility Reward (via log-prob differences).<br>3. `DomainClassifier`: Wraps the pre-trained domain classifier. |
| **`rewards.py`** | **Reward computation logic**.<br>1. **Utility**: Difference between $P(\text{pos}|z)$ and $P(\text{neg}|z)$, relative to a baseline.<br>2. **Stability**: Consistency in embedding similarity between History A/B and Summary A/B.<br>3. **Domain**: Entropy of the domain classifier’s prediction (higher is better).<br>4. **Format/Length**: Penalties for format violations or undesirable length. |
| **`train.py`** | **Step 2: Main GRPO training script**.<br>1. Initializes the NPU environment and models.<br>2. Loads the pre-trained domain classifier.<br>3. Executes the GRPO loop: sample K summaries → compute rewards → calculate advantage → backpropagate to update LoRA weights. |
| **`eval.py`** | **Step 3: Evaluation script**.<br>1. Loads trained LoRA weights.<br>2. Evaluates on a specified target domain.<br>3. Reports Utility Gain (accuracy improvement from using $z$) and Domain Entropy. |

---


## 3. Experimental Workflow

### 3.1 Environment Setup (Ascend NPU)
Ensure Huawei Ascend PyTorch (`torch_npu`) and dependencies are installed:
```bash
pip install -r requirements.txt
```

### 3.2 Data Preparation
Place data in `D:\Wangxf\LLM Personalization\ModelArts\Global Preference\25domain`.
Expected format:
```json
{
    "user_id": 1,
    "dialogues": [{"conversation": [{"speaker": "user", "text": "..."}, ...]}],
    "qa": [{"question": "...", "personalized_answer": "...", "general_answer": "..."}],
    "metadata": [{"category": "Animal", "entity": "habitat restoration"}]
}
```

### 3.3 Step 1: Pre-train the Domain Classifier  
First, train a lightweight classifier (DistilBERT) to later determine whether generated summaries contain domain-specific features.

```powershell
python src/pretrain_domain_clf.py --data_path "D:\Wangxf\LLM Personalization\ModelArts\Global Preference\25domain" --output_dir "./models/domain_clf" --epochs 3
```

- This step will produce `./models/domain_clf/domain_clf_contrastive.pt`。
- **Note**: Ensure that the `distilbert-base-uncased` model is accessible either from Hugging Face or a local path.

### 3.4 Step 2: GRPO Training (Main Training)
Load the domain classifier trained in the previous step and begin GRPO preference learning.

```powershell
python src/train.py --data_path "D:\Wangxf\LLM Personalization\ModelArts\Global Preference\25domain" --domain_clf_path "./models/domain_clf/domain_clf_contrastive.pt" --output_dir "./output_lora_v1" --epochs 3 --batch_size 1 --lr 1e-5 --num_samples 4
```

**Key Parameters**:
- `--num_samples 4`: Sample count $K=4$。Can be adjusted to 2 if memory-sensitive.
- `--target_domain`: Default is empty (Dynamic LODO mode). If specified, the domain will be included in the training set.

Real-time Reward Explanation in Console:：
- `Util`: Utility reward (downstream task improvement)
- `Dom`: Domain reward (entropy, higher is better)

### 3.5 Step 3: Model Evaluation (Evaluation)
Test the model on an unseen domain (e.g., Politics):

```powershell
python src/eval.py --checkpoint_path "./output_lora_v1/checkpoint_3" --data_path "D:\Wangxf\LLM Personalization\ModelArts\Global Preference\25domain" --target_domain "Politics"
```

Output Metrics:
- **Utility Gain**:  Improvement in accuracy of personalized responses.
- **Domain Entropy**: Domain neutrality score of the summary.

---

## 4. Common Issues
- **OOM**: Reduce `--num_samples` or `--batch_size`。
- **Loss Fluctuation**: Loss fluctuations during the early exploration phase of GRPO are normal.
- **NPU Compatibility**: The code includes automatic `torch_npu detection` logic; please ensure environment variables are correctly configured.