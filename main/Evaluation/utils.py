
import json
import os
import torch
import logging
from typing import List, Dict, Any, Union, Optional
from dataclasses import dataclass

from .config import EvalConfig

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("EvalUtils")

@dataclass
class UserSample:
    user_id: int
    domain: str
    dialogues: List[Dict] 
    qa_pairs: List[Dict] 
    metadata: List[Dict] 

class DataLoader:
    
    @staticmethod
    def load_user_data(domain: str, split: str = "test", limit: Optional[int] = None) -> List[UserSample]:

        file_path = os.path.join(EvalConfig.DATA_DIR, f"{domain}.jsonl")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Data file not found: {file_path}")
            
        samples = []
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for idx, line in enumerate(f):
                    if limit and idx >= limit:
                        break
                    
                    data = json.loads(line.strip())

                    if "user_id" not in data or "qa" not in data:
                        logger.warning(f"Skipping invalid line in {domain}.jsonl: missing fields")
                        continue
                        
                    sample = UserSample(
                        user_id=data["user_id"],
                        domain=domain,
                        dialogues=data.get("dialogues", []),
                        qa_pairs=data.get("qa", []),
                        metadata=data.get("metadata", [])
                    )
                    samples.append(sample)
                    
            logger.info(f"Loaded {len(samples)} samples from domain: {domain}")
            return samples
            
        except Exception as e:
            logger.error(f"Error loading data for domain {domain}: {str(e)}")
            raise

    @staticmethod
    def load_global_preferences() -> Dict[int, str]:

        path = EvalConfig.GLOBAL_PREF_PATH
        if not os.path.exists(path):
            logger.warning(f"Global preference file not found: {path}")
            return {}
            
        prefs = {}
        try:
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    data = json.loads(line.strip())

                    uid = data.get("user_id")
                    summary = data.get("summary") or data.get("preference") or data.get("global_preference")
                    if uid is not None and summary:
                        prefs[uid] = summary
            logger.info(f"Loaded {len(prefs)} global preferences")
            return prefs
        except Exception as e:
            logger.error(f"Error loading global preferences: {str(e)}")
            return {}

class EmbeddingLoader:

    
    @staticmethod
    def load_domain_embeddings() -> Union[Dict[str, torch.Tensor], torch.Tensor]:

        path = EvalConfig.DOMAIN_EMBEDDING_PATH
        if not os.path.exists(path):
            raise FileNotFoundError(f"Domain embedding file not found: {path}")
            
        try:

            data = torch.load(path, map_location="cpu")

            if isinstance(data, dict):
                logger.info(f"Loaded domain embeddings (dict) with keys: {list(data.keys())[:5]}...")
                return data

            logger.info(f"Loaded domain embeddings (tensor) of shape: {data.shape}")
            return data
            
        except Exception as e:
            logger.error(f"Error loading domain embeddings: {str(e)}")
            raise

class ModelUtils:

    
    @staticmethod
    def format_input_for_llm(dialogues: List[Dict], question: str, global_pref: str = "") -> str:

        prompt_parts = []
        
        if global_pref:
            prompt_parts.append(f"User Profile: {global_pref}\n")
            
        prompt_parts.append("Conversation History:")
        for diag in dialogues:
            for turn in diag.get("conversation", []):
                role = "User" if turn["speaker"] == "user" else "Assistant"
                prompt_parts.append(f"{role}: {turn['text']}")
        
        prompt_parts.append(f"\nUser: {question}")
        prompt_parts.append("Assistant:")
        
        return "\n".join(prompt_parts)

