import sys
import os
import logging
import argparse

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# from Evaluation.config import EvalConfig 

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Benchmark")

def benchmark():
    print("Benchmark Comparison utility.")
    print("Compare:")
    print("1. Vanilla Llama-3 (Zero-shot)")
    print("2. In-Context Learning (ICL)")
    print("3. Standard LoRA (Trained on mixed data)")
    print("4. Meta-LoRA (Our Method)")
    

    
    print("\nInstruction:")
    print("Please run '4_meta_lora/evaluate_personalization.py' with different checkpoints/settings to gather data.")
    print("Then use mapping specific parsing to aggregate results.")

if __name__ == "__main__":
    benchmark()
