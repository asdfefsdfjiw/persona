
import json
import pickle
import numpy as np


def prepare_domain_features():

    domain_features = {}
    

    art_features = np.array([
        147.0, 

        0.109, 0.024, 0.37, 0.024, 0.0, 0.037, 0.049, 0.0, 
        0.046, 0.012, 0.171, 0.073, 0.0, 0.012, 0.110,

        0.00, 0.02, 0.57, 0.02, 0.02, 0.01, 0.02, 0.16, 
        0.00, 0.01, 0.01, 0.01, 0.01, 0.02, 0.12,

        0.90, 0.85, 0.016, 0.790, 0.016, 0.343
    ])
    domain_features["Art"] = art_features
    

    # domain_features["Technology"] = np.array([...])
    # domain_features["Family"] = np.array([...])
    # ...
    
    return domain_features



def prepare_conversation_data():

    conversations = []

    example_1 = {
        "id": "art_001",
        "domain": "Art",
        "conversations": [
            {
                "from": "human",
                "value": "I'm interested in learning about Renaissance art. <DOMAIN_FEATURE> Can you give me some guidance on where to start?"
            },
            {
                "from": "gpt",
                "value": "Given the Art domain's emphasis on creative works and field of study (37% and 3.7% entity distribution), I'd recommend starting with the works of Leonardo da Vinci and Michelangelo at the Uffizi Gallery. Their masterpieces like 'The Birth of Venus' and 'David' exemplify the Renaissance focus on humanism and classical techniques. For a structured approach, consider visiting the Academia Gallery first, then the Pitti Palace to see the evolution of Renaissance styles chronologically."
            }
        ]
    }
    conversations.append(example_1)

    example_2 = {
        "id": "tech_001",
        "domain": "Technology",
        "conversations": [
            {
                "from": "human",
                "value": "How do I set up a home network? <DOMAIN_FEATURE>"
            },
            {
                "from": "gpt",
                "value": "For setting up a home network, you'll need a router, modem, and ethernet cables. Start by connecting your modem to the ISP line, then connect your router to the modem. Configure the router's SSID and password through 192.168.1.1. For optimal coverage, place the router centrally and elevate it."
            }
        ]
    }
    conversations.append(example_2)
    
    
    return conversations


def generate_training_files(output_dir="./training_data"):
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    domain_features = prepare_domain_features()
    features_path = os.path.join(output_dir, "domain_features.pkl")
    with open(features_path, 'wb') as f:
        pickle.dump(domain_features, f)


    conversations = prepare_conversation_data()
    conversations_path = os.path.join(output_dir, "conversations.json")
    with open(conversations_path, 'w', encoding='utf-8') as f:
        json.dump(conversations, f, indent=2, ensure_ascii=False)

    

def validate_data(conversations_path, features_path):


    with open(conversations_path, 'r') as f:
        conversations = json.load(f)
    
    
    domains_in_conversations = set()
    for conv in conversations:
        
        domains_in_conversations.add(conv["domain"])

        has_domain_token = False
        for turn in conv["conversations"]:
            if "<DOMAIN_FEATURE>" in turn["value"]:
                has_domain_token = True
                break
        if not has_domain_token:
            print(f"  warning: {conv['id']} no <DOMAIN_FEATURE>")
    
    print(f"domain : {domains_in_conversations}")
    

    with open(features_path, 'rb') as f:
        features = pickle.load(f)
    
    
    for domain, feat in features.items():
        assert len(feat) == 37, f"{domain} domain feature error: {len(feat)}"
    
    missing_features = domains_in_conversations - set(features.keys())
    if missing_features:
        print(f" no features: {missing_features}")
    

def convert_your_data_to_training_format(
    your_domain_features_file,
    your_conversations_file,    
    output_dir="./training_data"
):


    import pandas as pd
    
    # 
    # format: domain, entity_density, entity_dist_1, ..., personalization_6
    
    # 
    # df_features = pd.read_csv(your_domain_features_file)
    # domain_features = {}
    # for _, row in df_features.iterrows():
    #     domain_name = row['domain']
    #     features = row.values[1:].astype(float)  
    #     domain_features[domain_name] = features
    
    # 
    # : [{"domain": "Art", "question": "...", "personalized_answer": "..."}, ...]
    
    # 
    # with open(your_conversations_file, 'r') as f:
    #     raw_conversations = json.load(f)
    # 
    # conversations = []
    # for idx, item in enumerate(raw_conversations):
    #     conv = {
    #         "id": f"{item['domain']}_{idx}",
    #         "domain": item['domain'],
    #         "conversations": [
    #             {
    #                 "from": "human",
    #                 "value": f"{item['question']} <DOMAIN_FEATURE>"
    #             },
    #             {
    #                 "from": "gpt",
    #                 "value": item['personalized_answer']
    #             }
    #         ]
    #     }
    #     conversations.append(conv)
    
    # 
    # os.makedirs(output_dir, exist_ok=True)
    # ...
    
    pass


if __name__ == "__main__":
   
    generate_training_files()

    validate_data(
        conversations_path="./training_data/conversations.json",
        features_path="./training_data/domain_features.pkl"
    )
