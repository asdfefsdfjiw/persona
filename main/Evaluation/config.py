
import os
from dataclasses import dataclass, field
from typing import List, Optional

import torch


@dataclass
class EvalConfig:

    PROJECT_ROOT: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    BASE_MODEL: str = "meta-llama/Meta-Llama-3-8B-Instruct"
  
    DATA_DIR: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "25domain"
    ))
    GLOBAL_PREF_PATH: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "v1_1250_global_preferences.jsonl"
    ))
    # Pre-computed GNN domain embeddings (256-dim)
    DOMAIN_EMBEDDING_PATH: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Soft-token", "domain_embeddings_256.pt"
    ))
    
    # Domain Splits
    SOURCE_DOMAINS: List[str] = field(default_factory=lambda: [
        "Major", "Self-improvement", "Social_Media", "Family", "Forms_of_Living", 
        "Technology", "Environment", "Electronics", "Religion", "Art"
    ])
    TARGET_DOMAINS: List[str] = field(default_factory=lambda: [
        "Politics", "Music", "Finance", "Beauty", "Food"
    ])
    OTHER_DOMAINS: List[str] = field(default_factory=lambda: [
        "Book", "Sports", "Cooking_and_Baking", "Car", "Movie", 
        "Fashion", "Fitness", "Travel", "Animal", "Game"
    ])

    # HiCUPID Evaluation Model
    HICUPID_MODEL_PATH: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "HiCUPID-main", "Llama-3.2-3B-HiCUPID"
    ))
    HICUPID_ROOT: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "HiCUPID-main"
    ))

    # Global Preference GRPO
    GRPO_CHECKPOINT: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
        "Global_Preference_GRPO", "checkpoints", "latest"
    ))
    DOMAIN_CLASSIFIER_PATH: Optional[str] = None
    
    # Domain Retrieval
    RETRIEVAL_MODEL_PATH: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
        "Domain_Retrieval", "checkpoints", "graph_retriever.pth"
    ))
    TRAIN_DOMAIN_DATA_PATH: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
        "Domain_Retrieval", "checkpoints", "train_domain_data.pt"
    ))
    
    # Soft-token
    SOFT_TOKEN_ADAPTER: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
        "Soft-token", "checkpoints", "multidomain_adapter.bin"
    ))
    
    # Meta-LoRA
    META_LORA_CHECKPOINT: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
        "meta-lora", "output", "epoch_5"
    ))
    

    NUM_SAMPLES: int = 100
    FEW_SHOT_SIZES: List[int] = field(default_factory=lambda: [0, 5, 10])
    TOP_K_RETRIEVAL: int = 3

    FEW_SHOT_SIZES: List[int] = field(default_factory=lambda: [0, 1, 3, 5])

    TOP_K_RETRIEVAL: int = 3

    MAX_NEW_TOKENS: int = 256
    TEMPERATURE: float = 0.7
    TOP_P: float = 0.9

    USE_LLM_JUDGE: bool = True
    JUDGE_MODEL: str = "gpt-4"  
    JUDGE_API_KEY: Optional[str] = None  
 
    RESULTS_DIR: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "results"
    ))

    DEVICE: str = field(default_factory=lambda: 
        "npu:0" if hasattr(torch, 'npu') and torch.npu.is_available() 
        else ("cuda:0" if torch.cuda.is_available() else "cpu")
    )

    ALL_DOMAINS: List[str] = field(default_factory=lambda: [
        "Animal", "Art", "Beauty", "Book", "Car",
        "Cooking_and_Baking", "Electronics", "Environment", "Family", "Fashion",
        "Finance", "Fitness", "Food", "Forms_of_Living", "Game",
        "Major", "Movie", "Music", "Politics", "Religion",
        "Self-improvement", "Social_Media", "Sports", "Technology", "Travel"
    ])
    

    TEST_DOMAINS: List[str] = field(default_factory=lambda: [
        "Politics", "Religion", "Finance"
    ])
    

    TRAIN_DOMAINS: List[str] = field(default_factory=lambda: [
        "Animal", "Art", "Beauty", "Book", "Car",
        "Cooking_and_Baking", "Electronics", "Environment", "Family", "Fashion",
        "Fitness", "Food", "Forms_of_Living", "Game",
        "Major", "Movie", "Music",
        "Self-improvement", "Social_Media", "Sports", "Technology", "Travel"
    ])
    
    def __post_init__(self):
        """初始化后处理"""

        os.makedirs(self.RESULTS_DIR, exist_ok=True)

        if self.JUDGE_API_KEY is None:
            self.JUDGE_API_KEY = os.environ.get("OPENAI_API_KEY")


@dataclass  
class MetricConfig:

    ROUGE_TYPES: List[str] = field(default_factory=lambda: ["rouge1", "rouge2", "rougeL"])

    BERTSCORE_MODEL: str = "microsoft/deberta-xlarge-mnli"
    BERTSCORE_LANG: str = "en"

    NUM_DOMAINS_FOR_ENTROPY: int = 25
    
    CLUSTER_METRICS: List[str] = field(default_factory=lambda: [
        "silhouette", "davies_bouldin", "calinski_harabasz"
    ])


@dataclass
class VisualizationConfig:


    DIM_REDUCTION: str = "tsne"  # "tsne", "umap", "pca"

    TSNE_PERPLEXITY: int = 30
    TSNE_N_ITER: int = 1000

    UMAP_N_NEIGHBORS: int = 15
    UMAP_MIN_DIST: float = 0.1
    

    FIGURE_SIZE: tuple = (12, 8)
    DPI: int = 150
    STYLE: str = "seaborn-v0_8-whitegrid"

    COLORMAP: str = "tab20"


def get_config() -> EvalConfig:

    return EvalConfig()


def get_metric_config() -> MetricConfig:

    return MetricConfig()


def get_viz_config() -> VisualizationConfig:

    return VisualizationConfig()


if __name__ == "__main__":

    cfg = get_config()
    print(f"Device: {cfg.DEVICE}")
    print(f"Data Dir: {cfg.DATA_DIR}")
    print(f"Results Dir: {cfg.RESULTS_DIR}")
    print(f"Test Domains: {cfg.TEST_DOMAINS}")
