
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import pickle
import json
import argparse


def load_model_and_tokenizer(model_path):
    print(f"Loading model from {model_path}...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
    except:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto"
        )
    model.eval()
    
    print("✓ Model loaded")
    return model, tokenizer


def load_domain_features(features_path):
    print(f"Loading domain features from {features_path}...")
    
    with open(features_path, 'rb') as f:
        domain_features = pickle.load(f)
    
    print(f"✓ Loaded {len(domain_features)} domain features")
    return domain_features


def generate_response(model, tokenizer, domain_features, domain_name, user_question, 
                     max_new_tokens=200, temperature=0.7, top_p=0.9):
   
    if domain_name not in domain_features:
        raise ValueError(f"Domain '{domain_name}' not found. Available: {list(domain_features.keys())}")

    features = torch.tensor(domain_features[domain_name], dtype=torch.float32).unsqueeze(0)
    
    prompt = f"""<|start_header_id|>user<|end_header_id|>

{user_question} <DOMAIN_FEATURE><|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""
    
    # Tokenize
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            domain_features=features.to(model.device),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    if "<|start_header_id|>assistant<|end_header_id|>" in response:
        response = response.split("<|start_header_id|>assistant<|end_header_id|>")[-1].strip()
    
    return response


def interactive_mode(model, tokenizer, domain_features):

    
    print(f"\nAvailable domains: {', '.join(domain_features.keys())}")
    
    while True:
        print("\n" + "-"*60)
        domain = input("Domain: ").strip()
        if domain.lower() == 'quit':
            break
        
        if domain not in domain_features:
            print(f"❌ Unknown domain. Available: {list(domain_features.keys())}")
            continue
        
        question = input("Question: ").strip()
        if question.lower() == 'quit':
            break
        
        print("\nGenerating response...")
        response = generate_response(
            model, tokenizer, domain_features, domain, question
        )
        
        print(f"\nResponse:\n{response}")


def batch_inference(model, tokenizer, domain_features, test_file, output_file):
    print(f"Loading test data from {test_file}...")
    
    with open(test_file, 'r') as f:
        test_data = json.load(f)
    
    results = []
    
    for idx, item in enumerate(test_data):
        domain = item['domain']
        question = item['question']
        
        print(f"\n[{idx+1}/{len(test_data)}] Domain: {domain}")
        print(f"Question: {question}")
        
        try:
            response = generate_response(
                model, tokenizer, domain_features, domain, question
            )
            print(f"Response: {response[:100]}...")
            
            results.append({
                'domain': domain,
                'question': question,
                'response': response,
                'ground_truth': item.get('answer', None)
            })
        except Exception as e:
            print(f"Error: {e}")
            results.append({
                'domain': domain,
                'question': question,
                'error': str(e)
            })

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Results saved to {output_file}")


def show_domain_info(domain_features, domain_name):

    if domain_name not in domain_features:
        print(f"Domain '{domain_name}' not found")
        return
    
    features = domain_features[domain_name]
    
    print(f"\n{'='*60}")
    print(f"Domain: {domain_name}")
    print(f"{'='*60}")
    
 
    entity_types = [
        "activity", "product", "concept", "field_of_study", "creative_work",
        "person", "lifestyle", "media_content", "skill", "organization",
        "location", "event", "technology", "social_issue", "other"
    ]
    entity_dist = features[1:16]
    top_entities = sorted(zip(entity_types, entity_dist), key=lambda x: x[1], reverse=True)[:5]
    for etype, prob in top_entities:
        print(f"  {etype}: {prob:.3f}")
    
    intent_types = [
        "Planning", "Troubleshooting", "How-To Guidance", "Recommendation",
        "Relaxation", "Comparison", "Sustainability", "Explanation",
        "Spiritual Guidance", "Motivation", "Energy Efficiency",
        "Personal Growth", "Safety Guidance", "Community Engagement",
        "Information Request"
    ]
    intent_dist = features[16:31]
    top_intents = sorted(zip(intent_types, intent_dist), key=lambda x: x[1], reverse=True)[:5]
    for itype, prob in top_intents:
        print(f"  {itype}: {prob:.3f}")
    personalization_names = [
        "uses_persona_entity", "targets_user_scenario",
        "explicit_history_recall", "adds_specific_entities_or_objects",
        "more_structured", "more_expressive_or_stylistic"
    ]
    personalization = features[31:37]
    for pname, pval in zip(personalization_names, personalization):
        print(f"  {pname}: {pval:.3f}")


def main():
    parser = argparse.ArgumentParser(description="Domain Personalization Inference")
    parser.add_argument("--model_path", type=str, required=True,
                       help="Path to trained model")
    parser.add_argument("--features_path", type=str, required=True,
                       help="Path to domain features PKL file")
    parser.add_argument("--mode", type=str, default="interactive",
                       choices=["interactive", "batch", "info"],
                       help="Inference mode")
    parser.add_argument("--test_file", type=str, default=None,
                       help="Test file for batch mode (JSON)")
    parser.add_argument("--output_file", type=str, default="./inference_results.json",
                       help="Output file for batch mode")
    parser.add_argument("--domain", type=str, default=None,
                       help="Domain name for info mode")

    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    
    args = parser.parse_args()

    domain_features = load_domain_features(args.features_path)
    
    if args.mode == "info":
        if args.domain is None:
            print("\nAvailable domains:")
            for domain in domain_features.keys():
                print(f"  - {domain}")
        else:
            show_domain_info(domain_features, args.domain)
    else:
        model, tokenizer = load_model_and_tokenizer(args.model_path)
        
        if args.mode == "interactive":
            interactive_mode(model, tokenizer, domain_features)
        elif args.mode == "batch":
            if args.test_file is None:
                raise ValueError("--test_file required for batch mode")
            batch_inference(model, tokenizer, domain_features, 
                          args.test_file, args.output_file)


if __name__ == "__main__":
    main()

