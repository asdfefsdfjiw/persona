import sys
import os
import argparse
import logging

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Evaluation.config import EvalConfig
from Evaluation.utils import DataLoader, EmbeddingLoader

# Fix import for numbered module
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "4_meta_lora"))
from evaluate_personalization import PersonalizationEvaluator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("EndToEnd")

def run_full_pipeline(user_id, target_domain, checkpoint_path):
    print("="*50)
    print(f"Running End-to-End Pipeline for User {user_id} on Domain {target_domain}")
    print("="*50)

    print("\n[Step 1] Loading Global Preference...")

    all_prefs = DataLoader.load_global_preferences()
    user_pref = all_prefs.get(user_id, "User prefers clear and concise answers.")
    print(f"Global Preference: {user_pref}")

    print("\n[Step 2] Retrieving Domain Soft Token...")

    embeddings = EmbeddingLoader.load_domain_embeddings()

    print(f"Soft token for '{target_domain}' will be injected during inference.")

    print("\n[Step 3] Loading Personalized Model (Meta-LoRA)...")
    evaluator = PersonalizationEvaluator(output_dir="results/end_to_end")
    evaluator.load_model(checkpoint_path, use_soft_token=True)
 
    print("\n[Step 4] Few-shot Adaptation...")

    try:
        samples = DataLoader.load_user_data(target_domain)
        user_sample = next((s for s in samples if s.user_id == user_id), None)
    except FileNotFoundError:
        logger.error(f"Data file for {target_domain} not found.")
        user_sample = None

    if user_sample:
        print(f"Found user history: {len(user_sample.dialogues)} dialogues.")
        print("Adapting model params to user style...")

        evaluator.adapt_to_user(user_sample.dialogues, target_domain, steps=5)
        
        print("\n[Step 5] Generating Personalized Response...")
        if user_sample.qa_pairs:
            qa = user_sample.qa_pairs[0]
            question = qa["question"]
            print(f"Question: {question}")
            
            response = evaluator.generate_response(question, target_domain)
            print(f"Generated Response: {response}")
            
            print(f"\nGround Truth (Personalized): {qa['personalized_answer']}")
            print(f"Ground Truth (General): {qa['general_answer']}")
        else:
            print("No QA pairs found for testing.")
    else:
        print(f"User {user_id} not found in {target_domain} dataset.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--user_id", type=int, default=16)
    parser.add_argument("--domain", type=str, default="Politics")
    parser.add_argument("--checkpoint", type=str, required=True)
    
    args = parser.parse_args()
    run_full_pipeline(args.user_id, args.domain, args.checkpoint)
