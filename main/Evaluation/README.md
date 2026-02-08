# 🔬 Evaluation Module

## Overview

The Evaluation module serves as a comprehensive assessment framework for the LLM personalization system, designed to validate the functionality, performance, and effectiveness of each sub-module. This module provides a complete evaluation pipeline ranging from individual component assessments to end-to-end workflow validation.

## 📁 Directory Structure

```
Evaluation/
├── README.md                    
├── config.py                    
├── metrics.py                   
├── utils.py                     
│
├── 1_global_preference/         
│   ├── evaluate_summary_quality.py  
│   ├── evaluate_utility.py          
│   └── evaluate_domain_agnostic.py  
│
├── 2_domain_retrieval/          
│   ├── evaluate_retrieval.py       
│   └── few_shot_demo.py            
│
├── 3_soft_token/                
│   ├── visualize_embeddings.py     
│   ├── analyze_projector.py        
│   └── evaluate_injection.py       
│
├── 4_meta_lora/                 
│   ├── evaluate_few_shot.py        
│   ├── evaluate_personalization.py 
│   ├── visualize_soft_token_effect.py  
│   └── ablation_study.py           
│
└── 5_end_to_end/                
    ├── full_pipeline_demo.py       
    └── benchmark_comparison.py     
```

## 🎯 Evaluation Objectives

### 1. Global Preference GRPO (`1_global_preference/`)

**Objective**: Validate whether the global preference extraction model can generate high-quality, domain-agnostic user preference summaries.

| Evaluation Dimension | Metric | Description |
|----------------------|--------|-------------|
| Summary Quality | ROUGE-L, BERTScore | Similarity to reference summaries |
| Utility Gain | ΔMargin = (P(y⁺\|z) - P(y⁻\|z)) - (P(y⁺\|∅) - P(y⁻\|∅)) | Benefit of summary for downstream tasks |
| Domain-Agnosticity | Domain Entropy, Classifier Perplexity | Ensures summaries do not leak domain-specific information |
| Consistency | Cross-Temporal Similarity | Stability across multiple generations from the same user |

### 2. Domain Retrieval (`2_domain_retrieval/`)

**Objective**: Validate the accuracy and practicality of domain similarity retrieval.

| Evaluation Dimension | Metric | Description |
|----------------------|--------|-------------|
| Retrieval Accuracy | Precision@K, Recall@K, NDCG@K | Comparison against human-annotated similar domains |
| Embedding Quality | Silhouette Score, Davies-Bouldin Index | Effectiveness of domain clustering |
| Few-shot Performance | Subjective Demonstration | Visual showcase of retrieved results |

### 3. Soft-token (`3_soft_token/`)

**Objective**: Validate whether the 256→4096 projector preserves domain semantic information.

| Evaluation Dimension | Metric | Description |
|----------------------|--------|-------------|
| Information Preservation | Reconstruction Error, Cosine Similarity | Semantic consistency before and after projection |
| Domain Discriminability | Inter-domain Distance, Intra-domain Variance | Separation between tokens from different domains |
| Injection Effect | Generation Perplexity, Topic Coherence | Impact on LLM generation quality |

### 4. Meta-LoRA (`4_meta_lora/`)

**Objective**: Validate whether meta-learned LoRA can rapidly adapt to new domains and produce personalized responses.

| Evaluation Dimension | Metric | Description |
|----------------------|--------|-------------|
| Few-shot Adaptation | 0/1/3/5-shot Performance Curve | Speed of adaptation |
| Personalization Quality | Win Rate (LLM-as-Judge), ROUGE, BERTScore | Response generation quality |
| Soft-token Contribution | Ablation: w/ vs w/o soft-token | Ablation study |
| Cross-domain Generalization | Held-out Domain Performance | Performance on unseen domains |

### 5. End-to-End (`5_end_to_end/`)

**Objective**: Validate the collaborative effectiveness of the complete pipeline.

| Evaluation Dimension | Metric | Description |
|----------------------|--------|-------------|
| Pipeline Completeness | Pipeline Success Rate | Correct chaining of all components |
| Benchmark Comparison | vs. Vanilla LLM, ICL, Standard LoRA | Relative improvement |
| Efficiency | Latency, Memory Usage | Inference efficiency |

## 🚀 Quick Start

### Environment Setup

```bash
pip install rouge-score bert-score matplotlib seaborn scikit-learn umap-learn plotly
```

### evaluate

#### 1. evaluate Global Preference model
```bash
cd Evaluation/1_global_preference
python evaluate_summary_quality.py --checkpoint ../Global_Preference_GRPO/checkpoints/epoch_10
python evaluate_utility.py --checkpoint ../Global_Preference_GRPO/checkpoints/epoch_10
```

#### 2. Demonstrate Domain Retrieval 
```bash
cd Evaluation/2_domain_retrieval
python few_shot_demo.py --target_domain Politics --k_shot 5
```

#### 3.Visualize Soft-token
```bash
cd Evaluation/3_soft_token
python visualize_embeddings.py --feature_path ../data/domain_embeddings_256.pt
```

#### 4.  Evaluate Meta-LoRA Personalization Effectiveness
```bash
cd Evaluation/4_meta_lora
python evaluate_few_shot.py --checkpoint ../meta-lora/output/epoch_5 --domain Animal
python evaluate_personalization.py --use_llm_judge
```

#### 5. End-to-End Demonstration
```bash
cd Evaluation/5_end_to_end
python full_pipeline_demo.py --user_id 12345 --domain Technology
```
## 📊 Metric Details  

### Automatic Metrics  

| Metric | Range | Higher Is Better | Purpose |
|--------|-------|------------------|---------|
| ROUGE-L | 0–1 | ✓ | Text overlap |
| BERTScore F1 | 0–1 | ✓ | Semantic similarity |
| Utility Gain | -∞ to +∞ | ✓ | Downstream task improvement |
| Domain Entropy | 0 to log(N) | ✓ | Domain-agnostic property |
| Win Rate | 0–100% | ✓ | Preference win rate |
| Perplexity | 1 to +∞ | ✗ | Generation fluency (lower is better) |

### LLM-as-Judge Evaluation  

Use GPT-4 or a comparable model as an evaluator for A/B testing:  
- **Personalization**: Whether the response reflects user preferences  
- **Relevance**: Whether the response stays on topic  
- **Fluency**: Language quality and naturalness  
- **Informativeness**: Whether the content provides meaningful value  

## 🔧 Configuration Guide  

Modify `config.py` to configure evaluation parameters:

```python
class EvalConfig:
   
    BASE_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
    

    DATA_DIR = "../data/25domain"
    GLOBAL_PREF_PATH = "../data/v1_1250_global_preferences.jsonl"
    DOMAIN_EMBEDDING_PATH = "../data/domain_embeddings_256.pt"
    

    GRPO_CHECKPOINT = "../Global_Preference_GRPO/checkpoints/latest"
    META_LORA_CHECKPOINT = "../meta-lora/output/epoch_5"
    SOFT_TOKEN_ADAPTER = "../Soft-token/checkpoints/multidomain_adapter.bin"

    NUM_SAMPLES = 100
    FEW_SHOT_SIZES = [0, 1, 3, 5]
    TOP_K_RETRIEVAL = 3
    
    # LLM-as-Judge
    JUDGE_MODEL = "gpt-4"  
```

## 📈 Output Format

Evaluation results will be saved to the `results/` directory:

```
results/
├── global_preference/
│   ├── summary_quality.json
│   ├── utility_metrics.json
│   └── domain_agnostic.json
├── domain_retrieval/
│   ├── retrieval_metrics.json
│   └── embedding_viz.html
├── soft_token/
│   ├── embedding_tsne.png
│   ├── projector_analysis.json
│   └── injection_comparison.json
├── meta_lora/
│   ├── few_shot_curve.png
│   ├── personalization_scores.json
│   └── ablation_results.json
└── end_to_end/
    ├── pipeline_demo.txt
    └── benchmark_comparison.json
```

## 🧪 Extending Evaluations

### Adding New Metrics

Add your metric in `metrics.py`:

```python
class MetricCalculator:
    @staticmethod
    def your_new_metric(prediction, reference):
        return score
```

#### Adding New Evaluation Tasks

1. Create a new Python file in the corresponding module directory  
2. Inherit from the `BaseEvaluator` class  
3. Implement the `evaluate()` method  

## ⚠️ Notes

1. **GPU Memory**: A GPU with at least 24GB VRAM is recommended for evaluation  
2. **Data Paths**: Ensure all data file paths are correctly configured  
3. **Model Checkpoints**: Make sure training is complete before running evaluation  
4. **LLM-as-Judge Cost**: Using GPT-4 for evaluation will incur API charges  

## 📚 References

- **ROUGE**: Lin, C. Y. (2004). *ROUGE: A Package for Automatic Evaluation of Summaries*.  
- **BERTScore**: Zhang, T., et al. (2020). *BERTScore: Evaluating Text Generation with BERT*.  
- **LLM-as-Judge**: Zheng, L., et al. (2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*.
