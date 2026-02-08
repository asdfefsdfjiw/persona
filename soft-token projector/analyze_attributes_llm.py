import os
import json
import glob
import torch
import argparse
from tqdm import tqdm
from typing import List, Dict
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM

try:
    import torch_npu
    from torch_npu.contrib import transfer_to_npu
    print("★ Detected Huawei Ascend NPU - Enabled torch_npu")
    DEVICE = "npu:0"
except ImportError:
    if torch.cuda.is_available():
        DEVICE = "cuda:0"
        print("★ Using CUDA GPU")
    else:
        DEVICE = "cpu"
        print("★ Using CPU")

PROMPT_USER_ANALYSIS = """
Analyze the following user input from a dialogue in the "{domain}" domain.

User Input: "{user_text}"

Please perform the following 3 tasks and output in JSON format:

1. **Entity Extraction & Classification**: 
   Extract key entities and classify them into ONE of these types: [activity, product, concept, field_of_study, creative_work, person, lifestyle, media_content, skill, organization, location, event, technology, social_issue, other].
   
2. **Intent Classification**: 
   Classify the user's intent into ONE of these types: [Planning, Troubleshooting, How-To_Guidance, Recommendation, Relaxation, Comparison, Sustainability, Explanation, Spiritual_Guidance, Motivation, Energy_Efficiency, Personal_Growth, Safety_Guidance, Community_Engagement, Information_Request].

3. **Question Type Analysis**:
   Analyze the phrasing style of the user's input. Classify into ONE of these types: [What_Question, How_Question, Why_Question, Context_First_Then_Question, YesNo_Question, Request_Command, Statement, Other].

Output Format (JSON only):
{{
  "entities": [{{"name": "entity_name", "type": "category"}}],
  "intent": "intent_category",
  "question_type": "type_category"
}}
"""

PROMPT_QA_COMPARISON = """
Compare the "General Answer" and "Personalized Answer" for the given question.

Question: "{question}"
General Answer: "{general_answer}"
Personalized Answer: "{personalized_answer}"
Metadata: {metadata}

Evaluate the Personalized Answer against the General Answer on these 8 dimensions. For each dimension, give a score from 0 (No/Worse) to 1 (Yes/Better).

1. **New Entities**: Does it introduce new, relevant entities not in the general answer?
2. **Context Relevance**: Is it more tailored to the specific user context/scenario?
3. **History/Metadata Usage**: Does it explicitly reference history or metadata (e.g., "Since you like...")?
4. **Subject Change**: Does it change the grammatical subject or focus to be more user-centric?
5. **Structure**: Is the structure significantly different (e.g., list vs paragraph) to suit the user?
6. **Sentiment/Style**: Is the tone/style more appropriate for the user (e.g., more empathetic or technical)?
7. **Hedging**: Is it more conservative/cautious (more hedging words) or more direct? (1 = significant change in hedging)
8. **Interactivity**: Is it more interactive (e.g., asking follow-up questions)?

Output Format (JSON only):
{{
  "new_entities": 0 or 1,
  "context_relevance": 0 or 1,
  "history_metadata_usage": 0 or 1,
  "subject_change": 0 or 1,
  "structure_change": 0 or 1,
  "sentiment_style_change": 0 or 1,
  "hedging_change": 0 or 1,
  "interactivity": 0 or 1
}}
"""

def parse_llm_json(text):
    try:
        start = text.find('{')
        end = text.rfind('}') + 1
        if start != -1 and end != -1:
            json_str = text[start:end]
            return json.loads(json_str)
    except Exception as e:
        pass
    return None

def analyze_domain(model, tokenizer, domain_file, analyse_num, output_dir):
    domain_name = os.path.basename(domain_file).replace("_data.jsonl", "")
    print(f"Processing domain: {domain_name}")
    
    data_samples = []
    with open(domain_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= analyse_num: break
            data_samples.append(json.loads(line))
    
    results = {
        "domain": domain_name,
        "entity_stats": {"total_entities": 0, "types": {}},
        "intent_stats": {},
        "question_type_stats": {},
        "personalization_scores": {k: 0.0 for k in ["new_entities", "context_relevance", "history_metadata_usage", "subject_change", "structure_change", "sentiment_style_change", "hedging_change", "interactivity"]},
        "sample_count": len(data_samples)
    }
    
    for item in tqdm(data_samples, desc=f"Analyzing {domain_name}"):

        user_texts = [t['text'] for t in item['dialogues']['conversation'] if t['speaker'] == 'user']

        qa_questions = [q['question'] for q in item['qa']]

        target_texts = []
        if user_texts: target_texts.append(user_texts[0])
        if qa_questions: target_texts.append(qa_questions[0])
        
        for text in target_texts:
            prompt = PROMPT_USER_ANALYSIS.format(domain=domain_name, user_text=text)
            messages = [
                {"role": "system", "content": "You are a data analyst. Output only valid JSON."},
                {"role": "user", "content": prompt}
            ]
            
            input_ids = tokenizer.apply_chat_template(messages, return_tensors="pt", add_generation_prompt=True).to(DEVICE)
            
            with torch.no_grad():
                outputs = model.generate(
                    input_ids, 
                    max_new_tokens=512, 
                    do_sample=False, 
                    temperature=0.1,
                    pad_token_id=tokenizer.eos_token_id
                )
            
            response = tokenizer.decode(outputs[0][input_ids.shape[1]:], skip_special_tokens=True)
            analysis = parse_llm_json(response)
            
            if analysis:
        
                if "entities" in analysis:
                    results["entity_stats"]["total_entities"] += len(analysis["entities"])
                    for ent in analysis["entities"]:
                        etype = ent.get("type", "other")
                        results["entity_stats"]["types"][etype] = results["entity_stats"]["types"].get(etype, 0) + 1
               
                if "intent" in analysis:
                    intent = analysis["intent"]
                    results["intent_stats"][intent] = results["intent_stats"].get(intent, 0) + 1
           
                if "question_type" in analysis:
                    qtype = analysis["question_type"]
                    results["question_type_stats"][qtype] = results["question_type_stats"].get(qtype, 0) + 1

        if item['qa']:
            qa = item['qa'][0]
            prompt = PROMPT_QA_COMPARISON.format(
                question=qa['question'],
                general_answer=qa['general_answer'],
                personalized_answer=qa['personalized_answer'],
                metadata=json.dumps(item.get('metadata', {}))
            )
            
            messages = [
                {"role": "system", "content": "You are an expert evaluator. Output only valid JSON."},
                {"role": "user", "content": prompt}
            ]
            
            input_ids = tokenizer.apply_chat_template(messages, return_tensors="pt", add_generation_prompt=True).to(DEVICE)
            
            with torch.no_grad():
                outputs = model.generate(
                    input_ids, 
                    max_new_tokens=256, 
                    do_sample=False, 
                    temperature=0.1,
                    pad_token_id=tokenizer.eos_token_id
                )
            
            response = tokenizer.decode(outputs[0][input_ids.shape[1]:], skip_special_tokens=True)
            scores = parse_llm_json(response)
            
            if scores:
                for k in results["personalization_scores"]:
                    if k in scores:
                        results["personalization_scores"][k] += float(scores[k])

    if results["sample_count"] > 0:
        for k in results["personalization_scores"]:
            results["personalization_scores"][k] /= results["sample_count"]

    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"{domain_name}_llm_features.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f"Saved analysis to {output_file}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="S_data", help="Directory containing {domain}_data.jsonl")
    parser.add_argument("--output_dir", type=str, default="domain_features/llm", help="Output directory")
    parser.add_argument("--model_path", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct", help="Path to Llama 3 model")
    parser.add_argument("--analyse_num", type=int, default=50, help="Number of samples to analyze per domain")
    args = parser.parse_args()

    print(f"Loading model from {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, 
        torch_dtype=torch.float16,
        device_map=DEVICE,
        trust_remote_code=True
    )
    model.eval()

    files = glob.glob(os.path.join(args.data_dir, "*_data.jsonl"))
    print(f"Found {len(files)} domain files.")

    for f in files:
        analyze_domain(model, tokenizer, f, args.analyse_num, args.output_dir)

if __name__ == "__main__":
    main()
