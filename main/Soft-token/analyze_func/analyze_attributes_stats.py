import os
import json
import glob
import argparse
import numpy as np
import re
from collections import Counter
from math import log
from scipy.stats import entropy
from tqdm import tqdm
import nltk
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Ensure NLTK resources are downloaded
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    print("Downloading NLTK stopwords...")
    nltk.download('stopwords')

try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    print("Downloading NLTK VADER lexicon...")
    nltk.download('vader_lexicon')

# NLTK Stopwords
STOP_WORDS = set(stopwords.words('english'))

# Manual Domain-Agnostic Common Words (User Suggestion)
MANUAL_COMMON_WORDS = {
    "like", "include", "provide", "involve", "use", "make", "help", "could", "would",
    "also", "often", "many", "much", "well", "get", "take", "go", "come", "see", "know",
    "think", "say", "tell", "ask", "need", "want", "try", "find", "give", "look", "feel",
    "become", "seem", "show", "call", "keep", "start", "begin", "let", "put", "set",
    "may", "might", "must", "can", "will", "shall", "should", "really", "actually",
    "probably", "maybe", "perhaps", "certainly", "absolutely", "yes", "no", "ok", "okay",
    "thanks", "thank", "please", "hello", "hi", "etc", "eg", "ie"
}
STOP_WORDS.update(MANUAL_COMMON_WORDS)

# VADER Analyzer
sia = SentimentIntensityAnalyzer()

def build_global_stopwords(data_dir, domains, sample_per_domain=200, top_k=50):
    print("Scanning for global domain-agnostic common words...")
    global_counter = Counter()
    
    for domain in domains:
        fpath = os.path.join(data_dir, f"{domain}.jsonl")
        if not os.path.exists(fpath): continue
        
        with open(fpath, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i >= sample_per_domain: break
                try:
                    item = json.loads(line)
                    text_content = ""
                    # Extract text from dialogues
                    if 'dialogues' in item:
                        for d in item['dialogues']:
                            for t in d.get('conversation', []):
                                text_content += t.get('text', "") + " "
                    # Extract text from qa
                    if 'qa' in item:
                        for q in item['qa']:
                            text_content += q.get('question', "") + " "
                            text_content += q.get('personalized_answer', "") + " "
                    
                    tokens = tokenize(text_content)
                    # Only count words NOT already in STOP_WORDS
                    tokens = [t for t in tokens if t not in STOP_WORDS]
                    global_counter.update(tokens)
                except: continue
    
    # Get top K most common words across all domains
    common_words = [w for w, c in global_counter.most_common(top_k)]
    print(f"Identified {len(common_words)} additional global common words: {common_words}")
    return set(common_words)

def calculate_ttr(tokens):
    if not tokens: return 0.0
    return len(set(tokens)) / len(tokens)

def get_bucket(length):
    if length < 50: return "short"
    elif length < 150: return "medium"
    elif length < 300: return "long"
    else: return "extra_long"

def tokenize(text):
    return re.findall(r'\w+', text.lower())

def analyze_domain_stats(domain_file, analyse_num, output_dir):
    domain_name = os.path.basename(domain_file).replace("_data.jsonl", "").replace(".jsonl", "")
    print(f"Processing stats for: {domain_name}")
    
    data_samples = []
    with open(domain_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= analyse_num: break
            try:
                data_samples.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    total_tokens_all = 0
    total_turns_all = 0
    
    total_tokens_user = 0
    total_turns_user = 0
    
    subjective_word_count = 0

    domain_word_counter = Counter()
    
    # TTR Buckets
    ttr_buckets = {"short": [], "medium": [], "long": [], "extra_long": []}
    
    # Relation Diversity
    relations = []

    for item in tqdm(data_samples, desc=f"Analyzing {domain_name}", unit="dialogue"):
        if 'dialogues' in item:
            for dialogue in item['dialogues']:
                if 'conversation' not in dialogue: continue
                
                turns = dialogue['conversation']
                dialogue_tokens = []
                
                for turn in turns:
                    text = turn.get('text', "")
                    role = turn.get('speaker', "")

                    tokens = tokenize(text)
                    count = len(tokens)
                    
                    total_turns_all += 1
                    total_tokens_all += count
                    domain_word_counter.update(tokens)
                    dialogue_tokens.extend(tokens)

                    if role == 'user':
                        total_turns_user += 1
                        total_tokens_user += count
                   
                    for w in tokens:
                        if w in sia.lexicon:
                            subjective_word_count += 1
                
                # TTR per dialogue
                if dialogue_tokens:
                    ttr = calculate_ttr(dialogue_tokens)
                    bucket = get_bucket(len(dialogue_tokens))
                    ttr_buckets[bucket].append(ttr)

        # Process QA data as well
        if 'qa' in item:
            for qa_pair in item['qa']:
                qa_tokens = []
                
                # Question (User)
                if 'question' in qa_pair:
                    text = qa_pair['question']
                    tokens = tokenize(text)
                    count = len(tokens)
                    
                    total_turns_all += 1
                    total_tokens_all += count
                    total_turns_user += 1
                    total_tokens_user += count
                    
                    domain_word_counter.update(tokens)
                    qa_tokens.extend(tokens)
                    
                    for w in tokens:
                        if w in sia.lexicon:
                            subjective_word_count += 1

                # Personalized Answer (Assistant)
                if 'personalized_answer' in qa_pair:
                    text = qa_pair['personalized_answer']
                    tokens = tokenize(text)
                    count = len(tokens)
                    
                    total_turns_all += 1
                    total_tokens_all += count
                    # Not user
                    
                    domain_word_counter.update(tokens)
                    qa_tokens.extend(tokens)
                    
                    for w in tokens:
                        if w in sia.lexicon:
                            subjective_word_count += 1
                            
                # TTR per QA pair (treated as a short dialogue)
                if qa_tokens:
                    ttr = calculate_ttr(qa_tokens)
                    bucket = get_bucket(len(qa_tokens))
                    ttr_buckets[bucket].append(ttr)
            
        # Metadata Relations
        if 'metadata' in item:
            for meta in item['metadata']:
                if 'relation' in meta:
                    relations.append(meta['relation'])

    avg_tokens_per_turn_all = total_tokens_all / total_turns_all if total_turns_all > 0 else 0
    avg_tokens_per_turn_user = total_tokens_user / total_turns_user if total_turns_user > 0 else 0
    
    subjective_ratio = subjective_word_count / total_tokens_all if total_tokens_all > 0 else 0
    
    rare_token_count = sum(count for word, count in domain_word_counter.items() if count <= 5)
    rare_word_ratio = rare_token_count / total_tokens_all if total_tokens_all > 0 else 0
    
    bucket_ttr = {}
    for b, vals in ttr_buckets.items():
        bucket_ttr[b] = sum(vals) / len(vals) if vals else 0.0
        
    # Relation Diversity (Entropy)
    rel_counts = Counter(relations)
    total_rels = len(relations)
    if total_rels > 0:
        probs = [count / total_rels for count in rel_counts.values()]
        relation_entropy = entropy(probs)
    else:
        relation_entropy = 0.0

    content_word_counts = {k: v for k, v in domain_word_counter.items() if k not in STOP_WORDS}
    total_content_tokens = sum(content_word_counts.values())
    
    if total_content_tokens > 0:
        probs = [count / total_content_tokens for count in content_word_counts.values()]
        topic_entropy = entropy(probs)

        top_keywords = [w for w, c in Counter(content_word_counts).most_common(10)]
    else:
        topic_entropy = 0.0
        top_keywords = []

    results = {
        "domain": domain_name,
        "linguistic_features": {
            "avg_tokens_per_turn_all": avg_tokens_per_turn_all,
            "avg_tokens_per_turn_user": avg_tokens_per_turn_user,
            "rare_word_ratio": rare_word_ratio,
            "subjective_ratio": subjective_ratio,
            "bucket_ttr": bucket_ttr,
            "relation_entropy": relation_entropy
        },
        "topic_features": {
            "topic_entropy": topic_entropy,
            "top_keywords": top_keywords
        }
    }
    
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"{domain_name}_stats_features.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f"Saved stats to {output_file}")

DOMAINS = [
    "Technology", "Religion", "Art", "Book", "Politics", "Social_Media", "Sports", 
    "Cooking_and_Baking", "Self-improvement", "Electronics", "Forms_of_Living", 
    "Finance", "Major", "Car", "Movie", "Music", "Fashion", "Beauty", "Fitness", 
    "Family", "Travel", "Environment", "Animal", "Food", "Game"
]

def main():
    parser = argparse.ArgumentParser()
    # Default to 'output_by_category' in the same directory as this script
    default_data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output_by_category")
    
    parser.add_argument("--data_dir", type=str, default=default_data_dir, help="Directory containing domain .jsonl files")
    parser.add_argument("--output_dir", type=str, default="domain_features/stats", help="Output directory")
    parser.add_argument("--analyse_num", type=int, default=1000, help="Number of samples to analyze per domain")
    args = parser.parse_args()

    print(f"Data Directory: {args.data_dir}")
    
    if not os.path.exists(args.data_dir):
        print(f"Error: Data directory '{args.data_dir}' does not exist.")
        # Fallback to current directory check or user provided path
        if args.data_dir == default_data_dir:
             print("Trying current directory 'output_by_category'...")
             args.data_dir = "output_by_category"

    global_stopwords = build_global_stopwords(args.data_dir, DOMAINS)
    STOP_WORDS.update(global_stopwords)
    print(f"Total Stopwords count: {len(STOP_WORDS)}")

    for domain in DOMAINS:
        file_path = os.path.join(args.data_dir, f"{domain}.jsonl")
        if os.path.exists(file_path):
            analyze_domain_stats(file_path, args.analyse_num, args.output_dir)
        else:
            print(f"Warning: File not found for domain '{domain}': {file_path}")

if __name__ == "__main__":
    main()
