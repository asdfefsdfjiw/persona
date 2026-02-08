import sys
import os
import argparse
import logging
import random

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Evaluation.config import EvalConfig
from Evaluation.utils import DataLoader
from evaluate_retrieval import predict_topk, evaluate_retrieval

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("FewShotDemo")

def demonstrate_few_shot(target_domain, k_shot=3):
    # 1. Retrieve similar source domains
    # Using simple embedding similarity (as impled in evaluate_retrieval)
    print(f"Target Domain: {target_domain}")
    print("Retrieving similar Source Domains...")

    from Evaluation.utils import EmbeddingLoader
    embeddings = EmbeddingLoader.load_domain_embeddings()
    if isinstance(embeddings, dict):
        embed_dict = {k: v.numpy() for k,v in embeddings.items()}
    else:
         vectors = embeddings.numpy()
         labels = EvalConfig.SOURCE_DOMAINS + EvalConfig.TARGET_DOMAINS + EvalConfig.OTHER_DOMAINS
         embed_dict = {l: vectors[i] for i, l in enumerate(labels)}
         
    if target_domain not in embed_dict:
        print(f"Error: {target_domain} not in embeddings.")
        return

    source_names = EvalConfig.SOURCE_DOMAINS
    source_vecs = [embed_dict[n] for n in source_names]
    target_vec = [embed_dict[target_domain]]
    
    preds, _ = predict_topk(target_vec, source_vecs, source_names, k=3) # Top 3 domains
    retrieved_domains = preds[0]
    print(f"Selected Source Domains: {retrieved_domains}")
    
    # 2. Construct Few-shot prompt
    print("\nConstructing Few-shot Support Set...")
    support_set = []
    
    for domain in retrieved_domains:
        # Load samples from this domain
        try:
            samples = DataLoader.load_user_data(domain, limit=10)
            # Pick one random QA pair
            if samples:
                s = random.choice(samples)
                if s.qa_pairs:
                    qa = random.choice(s.qa_pairs)
                    support_set.append({
                        "domain": domain,
                        "question": qa['question'],
                        "answer": qa['personalized_answer']
                    })
        except:
            continue
            
    # Display
    print("\n" + "="*40)
    print(f"Generated {len(support_set)}-Shot Prompt for {target_domain}")
    print("="*40)
    
    for i, item in enumerate(support_set):
        print(f"[Shot {i+1} - from {item['domain']}]")
        print(f"Q: {item['question']}")
        print(f"A: {item['answer']}")
        print("-" * 20)
        
    print(f"\n[Target - {target_domain}]")
    print("Q: <Input Question>")
    print("A: <Predict Answer>")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_domain", type=str, default="Politics")
    parser.add_argument("--k_shot", type=int, default=3)
    args = parser.parse_args()
    
    demonstrate_few_shot(args.target_domain, args.k_shot)
