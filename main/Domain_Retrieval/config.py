import os

class Config:
    # ================= CLUSTER PATH CONFIGURATION =================

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.dirname(BASE_DIR)
    
    # [Input 1] Source Domain Analysis Results (20 domains)
    ANALYSIS_ROOT = os.path.join(PROJECT_ROOT, "Soft-token", "Graph")
    ENTITY_DIR = os.path.join(ANALYSIS_ROOT, "entity_analysis")
    INTENT_DIR = os.path.join(ANALYSIS_ROOT, "intent_analysis")
    STYLE_DIR = os.path.join(ANALYSIS_ROOT, "question_style_analysis")
    PERSONALIZATION_DIR = os.path.join(ANALYSIS_ROOT, "personalization_analysis")
    STATS_DIR = os.path.join(ANALYSIS_ROOT, "stats")
    
    # [Input 2] Pre-computed Source Vectors (256-dim)
    SOURCE_EMBEDDING_PATH = os.path.join(PROJECT_ROOT, "Soft-token", "domain_embeddings_256.pt")
    
    # [Input 3] Raw Data for Target Domains (for 0-shot/few-shot sampling)
    RAW_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "25domain")

    PROCESSED_DATA_PATH = os.path.join(BASE_DIR, "processed_multiview_data.pt")
    MODEL_SAVE_PATH = os.path.join(BASE_DIR, "saved_models")
    RESULT_SAVE_PATH = os.path.join(BASE_DIR, "experiment_results") # Not used directly in code but good for ref


    SBERT_MODEL_NAME = 'all-MiniLM-L6-v2' 
    
    # Target Domains (Held-out)
    TARGET_DOMAINS = ["Politics", "Music", "Finance", "Beauty", "Food"]
    
    # Feature Dimensions
    
    FEAT_DIMS = {
        "topic": 384,  # SBERT 'all-MiniLM-L6-v2' output dim
        "entity": 0,   
        "intent": 0,   
        "style": 0     
    }
    
    # Hyperparameters
    HIDDEN_DIM = 256 # Aligned with OUTPUT_DIM for consistency loss
    OUTPUT_DIM = 256
    DROPOUT = 0.1
    EPOCHS = 200
    LR = 0.005
    WEIGHT_DECAY = 5e-4
    CONTRASTIVE_WEIGHT = 0.1
    K_NEIGHBORS = 5
    TAU = 10.0
