
import sys
import os
import json
import logging
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Evaluation.config import EvalConfig
from Evaluation.utils import DataLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("DomainAgnostic")

def load_data_with_domains():
    
    # 1. Load Summaries
    pref_path = EvalConfig.GLOBAL_PREF_PATH
    user_prefs = {}
    with open(pref_path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            uid = data.get("user_id")
            summ = data.get("summary") or data.get("preference")
            if uid is not None and summ:
                user_prefs[uid] = summ
                
    # 2. Load Domain Mapping
    
    
    user_domains = {}
    all_domains = EvalConfig.SOURCE_DOMAINS + EvalConfig.TARGET_DOMAINS + EvalConfig.OTHER_DOMAINS
    
    logger.info("Mapping users to domains...")
    for domain in all_domains:
        try:
            samples = DataLoader.load_user_data(domain, limit=100) # Limit for speed
            for s in samples:
                user_domains[s.user_id] = domain
        except Exception:
            pass # Skip missing files
            
    # 3. Align
    X = []
    y = []
    for uid, summ in user_prefs.items():
        if uid in user_domains:
            X.append(summ)
            y.append(user_domains[uid])
            
    logger.info(f"Aligned {len(X)} samples with domain labels.")
    return X, y

def evaluate_domain_agnostic():
    X, y = load_data_with_domains()
    
    if len(X) < 50:
        logger.warning(f"Not enough data ({len(X)}) to run classifier evaluation.")
        return

    # Train Classifier
    logger.info("Training Domain Classifier (TF-IDF + LR)...")
    clf = make_pipeline(TfidfVectorizer(max_features=1000), LogisticRegression(max_iter=1000))
    
    # Cross Validation
    scores = cross_val_score(clf, X, y, cv=5)
    
    avg_acc = np.mean(scores)
    num_classes = len(set(y))
    random_base = 1.0 / num_classes if num_classes > 0 else 0
    
    print("=" * 40)
    print("Domain Agnostic Evaluation Results")
    print("=" * 40)
    print(f"Number of Classes (Domains): {num_classes}")
    print(f"Random Baseline Accuracy: {random_base:.4f}")
    print(f"Classifier Accuracy: {avg_acc:.4f}")
    print("-" * 40)
    
    if avg_acc < random_base * 2:
        print("Verdict: ✅ Summaries appear domain-agnostic (Accuracy is low)")
    else:
        print("Verdict: ⚠️ Summaries might contain domain cues (Accuracy is high)")
    print("=" * 40)

if __name__ == "__main__":
    evaluate_domain_agnostic()
