
import sys
import os
import torch
# Add current directory to path so imports work
sys.path.append(os.getcwd())
try:
    from Domain_Retrieval.data_processor import DataProcessor
    from Domain_Retrieval.config import Config
    
    print("Imports successful.")
    
    dp = DataProcessor()
    print("DataProcessor init successful.")
    
    # Mock vocabs for testing without full scan
    dp.vocabs["question_type"] = {"What_Question": 0, "How_Question": 1}
    dp.vocabs["entity"] = {"concept": 0, "product": 1}
    dp.vocabs["intent"] = {"Information_Seeking": 0}
    
    print("Testing get_single_domain_features for 'Animal'...")
    e, i, s = dp.get_single_domain_features("Animal")
    print(f"Success! Shapes: Entity={e.shape}, Intent={i.shape}, Style={s.shape}")
    print(f"Style Vector Preview: {s[:10]}...")
    
except Exception as e:
    import traceback
    traceback.print_exc()
