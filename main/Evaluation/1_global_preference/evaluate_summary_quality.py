

import sys
import os
import json
import logging
import numpy as np
from tqdm import tqdm
from collections import Counter

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Evaluation.config import EvalConfig
from Evaluation.utils import DataLoader
from Evaluation.metrics import RougeMetric, BertScoreMetric

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("GlobalPrefEval")

def calculate_diversity(texts):
    
    if not texts:
        return 0.0
    
    unique_grams = set()
    total_grams = 0
    for text in texts:
        words = text.split()
        for i in range(len(words)-1):
            gram = f"{words[i]} {words[i+1]}"
            unique_grams.add(gram)
            total_grams += 1
            
    if total_grams == 0:
        return 0.0
    return len(unique_grams) / total_grams

def evaluate_summary_quality():
    path = EvalConfig.GLOBAL_PREF_PATH
    logger.info(f"Loading summaries from {path}...")
    
    if not os.path.exists(path):
        logger.error(f"File not found: {path}")
        return

    summaries = []
    references = []
    has_ref = False
    
    lengths = []
    
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            summ = data.get("summary") or data.get("preference")
            if summ:
                summaries.append(summ)
                lengths.append(len(summ.split()))
                
                # Check for reference
                ref = data.get("gold_summary") or data.get("reference")
                if ref:
                    references.append(ref)
                    has_ref = True
    
    logger.info(f"Loaded {len(summaries)} summaries.")
    
    # 1. Basic Stats
    avg_len = np.mean(lengths) if lengths else 0
    diversity = calculate_diversity(summaries)
    
    print("-" * 30)
    print(f"Average Length (words): {avg_len:.2f}")
    print(f"Unique Bigram Ratio: {diversity:.4f}")
    
    # 2. Reference-based Metrics
    if has_ref and len(references) == len(summaries):
        print("-" * 30)
        logger.info("Computing ROUGE & BERTScore...")
        
        rouge_res = RougeMetric().compute(summaries, references)
        print(f"ROUGE-L: {rouge_res.scores['rougeL']:.4f}")
        
        # Consider enabling BERTScore if GPU available
        # bert_res = BertScoreMetric().compute(summaries, references)
        # print(f"BERTScore F1: {bert_res.scores['bertscore_f1']:.4f}")
    else:
        logger.info("No 'gold_summary' or 'reference' found in data. Skipping supervised metrics.")
    
    print("-" * 30)

if __name__ == "__main__":
    evaluate_summary_quality()
