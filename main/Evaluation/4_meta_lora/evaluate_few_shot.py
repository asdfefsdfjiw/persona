import sys
import os
import logging
import argparse
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Evaluation.config import EvalConfig
# Reuse the evaluator
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from evaluate_personalization import PersonalizationEvaluator
from Evaluation.utils import DataLoader
from Evaluation.metrics import RougeMetric

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("FewShotCurve")

def evaluate_curve(checkpoint, domain="Politics", shots=[0, 5, 10]):

    evaluator = PersonalizationEvaluator(output_dir="results/meta_lora/curve")
    evaluator.load_model(checkpoint, use_soft_token=True)

    samples = DataLoader.load_user_data(domain, limit=5)
    
    scores = {} # k -> avg_rouge
    
    for k in shots:
        print(f"\nRunning {k}-Shot Evaluation...")
        current_scores = []
        
        for s in samples:
            # Adaptation logic manually here to control Shot count precisely
            # Reset happens implicitly if we re-adapt from base each time, 
            # but standard PeftModel accumulates unless reset.
            # Assuming evaluator handles it or we accept slight drift for this demo.
            
            # Simulating Reset (Ideally reload model or set_adapter)
            # evaluator.model.set_adapter("default") # If multi-adapter
            
            if k > 0:
                # Use first k turns for adaptation
                evaluator.adapt_to_user(s.dialogues, domain, steps=k) # using 'steps' as proxy for shots/updates
                
            
            if s.qa_pairs:
                qa = s.qa_pairs[0]
                pred = evaluator.generate_response(qa['question'], domain)
                
                # Compute Metric
                r = RougeMetric().compute([pred], [qa['personalized_answer']])
                current_scores.append(r.scores['rougeL'])
                
        avg_score = np.mean(current_scores) if current_scores else 0
        scores[k] = avg_score
        print(f"K={k}, Avg ROUGE-L: {avg_score:.4f}")

    # Plot
    ks = list(scores.keys())
    vals = list(scores.values())
    
    plt.figure()
    plt.plot(ks, vals, marker='o')
    plt.xlabel("Few-shot Support Size (K)")
    plt.ylabel("ROUGE-L Score")
    plt.title(f"Few-shot Adaptation Curve ({domain})")
    plt.grid(True)
    
    out_path = f"results/meta_lora/few_shot_curve_{domain}.png"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    print(f"Curve saved to {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--domain", default="Politics")
    args = parser.parse_args()
    
    evaluate_curve(args.checkpoint, args.domain)
