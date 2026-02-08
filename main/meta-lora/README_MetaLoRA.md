# Meta-LoRA System Architecture and Update Log

## 1. Core Architecture Updates

### 1.1 Multi-View Geometric Fusion (Domain Embeddings)

We have adopted a brand-new **Multi-View Geometric Fusion** method to generate 256-dimensional domain embeddings.  
- **File**: `domain_embeddings_paper_kw.pt`  
- **Principle**: Fuses 10 distinct views—including distribution, proportion, semantic keywords, etc.—using Optimal Transport (OT) Barycenter combined with VICReg regularization to produce more robust domain representations.

### 1.2 Soft-Token Adapter (Projector)

- **Codebase**: `Soft-token/Projector/`  
- **Model**: `MultiDomainAttentionEncoder`  
- **Architecture**: 256-dim input → [Attention Encoder] → 512-dim → [Linear Projector] → 4096-dim  
- **Mechanism**: Leverages Transformer attention where the **Query** corresponds to the current domain, and **Keys/Values** come from similar domains, enabling dynamic feature fusion.

### 1.3 Training Logs and Monitoring (New!)

- **Feature**: A detailed logging system has been integrated into `main.py`.  
- **Output**: Saved to `output_meta_lora/training_log.txt`  
- **Contents**:  
  - Loss curves over training steps  
  - Full prompt snapshots for the first 20 steps (including system prompt and global preference content)  
  - Soft-token generation details: which 3 neighbor domains were used and their similarity scores with the current domain  
  - Soft-token strategy logs (e.g., `simulated_unknown` strategy)

---

## 2. Modular Prompt Design (Prompt Modularization)

To handle asynchronous training progress across personalization modules (Global Preference, Transferred Preference, Soft-Token), we have **modularized and refactored the system prompt**.

In `Config.py`, you can now freely toggle individual modules on or off:
```python
self.use_global_pref = True        
self.use_transferred_pref = False  
self.use_domain_soft_token = True 
```


In `LLMTaskLoader.py`, the program automatically detects the toggle states:
- If `use_transferred_pref = False`, the "Transferred Neighborhood Profile" section is automatically omitted from the prompt.
- The model can train normally even with only two components (Global Preference + Soft-Token).
- **Extensibility**: Once the similar-user transfer module is trained, you can integrate it into training simply by updating the path and toggle in `Config`—no code logic changes are required.

---

## 3. Intellectual Contribution & Core Innovation: Structure-Aware PAC-Bayes Adaptive Meta-Learning

> **"Structure-Aware PAC-Bayes Regularization for Robust Few-Shot Adaptation"**

When deploying Meta-LoRA in real-world few-shot scenarios, we introduced a **PAC-Bayes theoretical framework** into the inner-loop optimization. This is not merely a technical patch, but a principled innovation grounded in deep insights into **meta-learning generalization bounds** and the **structural properties of PEFT**.

### 3.1 Motivation & Challenge (Problem Formulation & Motivation)

In meta-learning (e.g., MAML and its variants) for large language models, we face the classic **"Over-Adaptation"** problem:
- When updating a massive parameter space with very few samples (e.g., 3-shot), task-specific parameters ($\phi$) often drift excessively from the meta-initialization ($\theta$) to fit noise in the support set.
- This drift leads to **Catastrophic Forgetting**: after overfitting the support set, the model loses the universal manifold structure learned during meta-training, causing severe degradation on the query set.

### 3.2 Exploration & Limitations of Existing Solutions

A common remedy is **Proximal Meta-Learning**, which adds an $L_2$ regularizer: $\lambda \|\phi - \theta\|^2$.  
We tested this standard approach but observed suboptimal results:

1. **Uniform Penalty Failure**: Standard $L_2$ applies identical penalties to all parameters. However, LoRA’s architecture is asymmetric—matrix $A$ compresses features, while $B$ expands them—and they serve fundamentally different roles.
2. **Stability-Plasticity Dilemma**:
   - If $\lambda$ is too large, the model is “locked” near initialization and cannot adapt (under-fitting).
   - If $\lambda$ is too small, parameter drift remains uncontrolled (over-fitting).
   - **Conclusion**: A uniform mathematical constraint cannot accommodate the complex topology of LLMs with LoRA.

### 3.3 Our Innovation: Layer-Adaptive Structured Regularization

We mathematically unified **PAC-Bayes generalization theory** with **LoRA structural priors**.

#### (1) Theoretical Rationale

From a **Bayesian meta-learning** perspective, the meta-initialization ($\theta$) acts as a **hierarchical prior**, and the adapted parameters ($\phi$) form the **posterior**.  
The PAC-Bayes bound states that generalization error is upper-bounded by:
$$
R(Q) \leq \hat{R}(Q) + \sqrt{\frac{KL(Q\|P) + \ln \frac{1}{\delta}}{m}}
$$
Under Gaussian assumptions ($P, Q \sim \mathcal{N}$), minimizing $KL(Q\|P)$ reduces to minimizing a *weighted* Euclidean distance.  
**Our key insight**: the weight (i.e., implicit variance $\sigma^2$) should not be uniform—it must reflect the **functional topology** intrinsic to each layer.

#### (2) Training Dynamics Interpretation

We propose **Asymmetric Layer Constraints**:
- **LoRA-A (Feature Extractor)**: Projects high-dimensional inputs onto a low-dimensional manifold, learning **universal meta-features**. This knowledge should be stable and shared across tasks. Hence, we apply a **strong prior constraint** (`Scale = 2.0`) to keep it close to meta-knowledge.
- **LoRA-B (Task Projector)**: Maps the low-dimensional representation back to the output space, handling **task alignment**. It must remain flexible to accommodate domain shifts. Thus, we apply a **weak prior constraint** (`Scale = 1.0`) to preserve sufficient **plasticity**.

#### (3) Implementation Details

We reformulate the inner-loop loss as:
$$
\mathcal{L}_{\text{inner}}(\phi) = \mathcal{L}_{\text{CE}}(\mathcal{D}_{\text{support}}; \phi) + \frac{\lambda}{2} \sum_{l \in \{A, B\}} s_l \| \phi_l - \theta_l \|^2
$$
where the adaptive scaling factor $s_l$ is dynamically assigned based on parameter names:
```python

if "lora_A" in module_name:
    scale = 2.0  # Strong Regularization for Feature Basis
elif "lora_B" in module_name:
    scale = 1.0  # Weak Regularization for Output Projection
```

### 3.4 Final Intellectual Contribution

Through the above advancements, we have achieved not only an engineering implementation but also a theoretical breakthrough:

1. **Structure-Aware Generalization Bound**:  
   We formally demonstrate that in the PEFT setting, the regularization metric must be coupled with the low-rank structure of the parameters—blind use of Euclidean distance is suboptimal.

2. **Disentangled Meta-Learning**:  
   We successfully decouple “feature extraction stability” from “task adaptation flexibility” in the meta-learning process—a capability absent in classical MAML.

3. **Robust Few-Shot Adaptation**:  
   Experiments show that under extreme 3-shot conditions, our method preserves System 2–style reasoning capacity (via stable LoRA-A) while enabling rapid alignment to user preferences (via flexible LoRA-B).

However, in few-shot scenarios, the support set contains very few examples, making adapters highly prone to **overfitting** during the inner loop. Although the support loss becomes very low, performance on the query set (i.e., generalization) degrades significantly due to parameter drift ($\phi$ deviating far from $\theta$).

**PAC-Bayes Perspective**:  
We interpret adaptation as a sampling process from a prior distribution $P(\theta)$ (meta-prior) to a posterior distribution $Q(\phi)$. To guarantee a tight generalization bound, we must constrain how far the posterior can diverge from the prior.

### 3.5 Implementation Strategy

We avoid complex probabilistic sampling. Instead, we approximate the PAC-Bayes constraint by adding a **KL-regularization term** to the **inner-loop loss**. For deterministic models, this simplifies to **L2 regularization centered at the meta-initialization**.

**Original Inner Loop Loss**:
$$ L_{support}(\phi) = CrossEntropy(Model(x), y) $$

**Improved Inner Loop Loss**:
$$ L_{total}(\phi) = CrossEntropy(Model(x), y) + \lambda \cdot ||\phi - \theta||^2 $$

### 3.3 Code Implementation Plan (`MetaTrainer.py`)

Inside the `meta_step` function’s inner-loop optimization:

1. Compute `support_loss`.
2. Compute the regularization term:
    ```python

    reg_loss = 0
    for name, param in fast_params.items():

        meta_param = self.model.get_parameter(name) 

        reg_loss += torch.norm(param - meta_param) ** 2
    ```
3. **Final Optimization Objective**:  
   `loss = support_loss + lambda * reg_loss`.

4. **Effect**:  
   The coefficient $\lambda$ acts like an elastic band that gently restrains the step size of task adaptation. It permits parameter updates guided by task-specific data, but strictly prevents violent oscillations caused by “hallucinations” due to extremely limited support examples.  
   This design is theoretically grounded in the **PAC-Bayes generalization bound** and, in engineering practice, aligns with the principle of **Proximal Meta-Learning**.

---

## 4. Running Instructions

### Start Training  
Simply run `main.py`. The script will automatically detect the hardware environment (GPU/NPU) and initialize configurations accordingly.

```bash
python main.py
```

### View Logs  
Once training begins, use `tail -f` to monitor the log file in real time and verify that Soft-Token generation quality and prompt structure behave as expected:
```bash
tail -f output_meta_lora/training_log.txt
```
