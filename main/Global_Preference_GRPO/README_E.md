# Global Preference Inference for Cross-Domain Personalization (GPI-CDP)

## 1. Overview
This project implements a **Global Preference Inference (GPI)** framework designed to solve the **cross-domain personalization** problem in Large Language Models (LLMs). 

Standard personalization methods often overfit to source domains, failing to generalize when the same user interacts in a new target domain. This framework learns to extract a **domain-invariant, user-stable Global Preference (GP)** summary from a user's multi-domain history. This GP captures high-level traits (verbosity, tone, reasoning style) rather than domain-specific keywords.

## 2. Methodology

The approach builds upon the **POPI (Policy Optimization for Personalized Interface)** paradigm, treating personalization as an "Inference-and-Conditioning" process.

### 2.1 Core Components
1.  **Global Preference Inference Model ($\pi_\phi$)**: 
    *   **Input**: A subset of user history $c$ (support set) from multiple source domains.
    *   **Output**: A natural language summary $z$ (the Global Preference).
    *   **Goal**: Generate $z$ that is useful, domain-agnostic, and stable.
2.  **Downstream LLM ($\pi_\theta$)**:
    *   **Status**: Frozen (e.g., Llama-3-8B).
    *   **Input**: Target query $x$ and Global Preference $z$.
    *   **Output**: Personalized response $y$.
    *   **Role**: Acts as an evaluator/simulator to measure the utility of $z$.

### 2.2 Training Objective (GRPO)
We optimize $\pi_\phi$ using **Group Relative Policy Optimization (GRPO)**. For each input $c$, we sample a group of $K$ outputs $\{z_1, ..., z_K\}$ and optimize based on their relative advantages.

The training is divided into three phases to progressively shape the preference representation:

#### Phase 1: Utility & Regularization
Focus on learning a useful preference summary.
*   **Utility Reward ($r_{util}$)**: Relative gain in preference margin.
    $$ \Delta m(x, z) = (\log \pi_\theta(y^+|x, z) - \log \pi_\theta(y^-|x, z)) - (\log \pi_\theta(y^+|x) - \log \pi_\theta(y^-|x)) $$
    $$ r_{util} = \sigma(\beta \cdot \Delta m) $$
*   **KL Penalty ($r_{kl}$)**: Constraint to a reference policy $\pi_{\phi, ref}$.
*   **Length Penalty ($r_{len}$)**: Discourages verbosity.

#### Phase 2: Domain-Confounding Aware Optimization
Introduce domain invariance to prevent overfitting to source domains.
*   **Domain Invariance Reward ($r_{dom}$)**: Maximizes the entropy of a pre-trained Domain Classifier $q_\psi(d|z)$.
    $$ r_{dom} = \frac{H(q_\psi(d|z))}{\log |D|} $$
    *   *Note*: The domain classifier is pre-trained on history snippets, questions, and profiles to be a robust discriminator.

#### Phase 3: Stability with Soft Gating
Enforce consistency across different history subsets for the same user.
*   **Gated Stability Reward ($r_{stab}$)**:
    *   Sample two support sets $c^{(a)}$ and $c^{(b)}$.
    *   Compute semantic similarity $s = \cos(e(c^{(a)}), e(c^{(b)}))$.
    *   Compute gate $g(s) = \sigma(\kappa \cdot (s - \tau))$.
    *   $$ r_{stab} = g(s) \cdot \cos(e(z_{core}^{(a)}), e(z_{core}^{(b)})) $$
    *   This ensures stability is enforced strongly only when the evidence subsets are semantically similar.

## 3. Experimental Protocol

### 3.1 Leave-One-Domain-Out (LODO)
*   **Training**: For each user, sample support history $c$ from $N-1$ source domains.
*   **Evaluation**: Test the generated $z$ on the held-out target domain.

### 3.2 Data Construction
*   **Support Set ($c$)**: A sampled subset of user history used to infer $z$.
*   **Query Triple ($x, y^+, y^-$)**: A behavioral constraint used to evaluate $z$.
*   **Domain Metadata**: Used to train the Domain Classifier and for LODO splitting.

## 4. Project Structure
```
.
├── README.md           # Project documentation
├── src/
│   ├── models.py       # Inference Model, Domain Classifier, Downstream LLM
│   ├── rewards.py      # Utility, Domain, Stability reward implementations
│   ├── train.py        # 3-Phase GRPO training loop
│   ├── data.py         # LODO dataset and sampling logic
│   ├── eval.py         # Evaluation script
│   └── pretrain_domain_clf.py # Script to pre-train the domain classifier
└── config.yaml         # (Optional) Hyperparameters
```

## 5. Usage

### Prerequisites
*   Python 3.8+
*   PyTorch
*   Transformers (HuggingFace)
*   Accelerate

### Step 1: Pre-train Domain Classifier
Before the main training, train the domain discriminator.
```bash
python src/pretrain_domain_clf.py --data_path "path/to/data.json"
```

### Step 2: Train Global Preference Extractor
Run the 3-phase training process.
```bash
python src/train.py \
    --base_model "meta-llama/Meta-Llama-3-8B-Instruct" \
    --data_path "path/to/data.json" \
    --domain_clf_path "path/to/saved_domain_clf"
```

### Step 3: Evaluation
Evaluate the model on held-out domains.
```bash
python src/eval.py \
    --checkpoint_path "checkpoints/final_model.pt" \
    --data_path "path/to/test_data.json"
```