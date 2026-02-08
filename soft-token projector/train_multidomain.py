
import os
import sys
import copy
import json
import pickle
import logging
import pathlib
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Sequence, Optional, List
import torch
from torch.utils.data import Dataset
import transformers
from transformers import Trainer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import torch_npu
    from torch_npu.contrib import transfer_to_npu
    print("★ Detected Huawei Ascend NPU - Enabled torch_npu & transfer_to_npu")
except ImportError:
    pass

sys.path.append(os.path.dirname(__file__))
from MultiDomain_Llama import MultiDomainLlamaForCausalLM, MultiDomainLlamaConfig
from MultiDomain_Qwen2 import MultiDomainQwen2ForCausalLM, MultiDomainQwen2Config
from MultiDomain_Llama import DEFAULT_DOMAIN_START_TOKEN, DEFAULT_DOMAIN_TOKEN, DEFAULT_DOMAIN_END_TOKEN

IGNORE_INDEX = -100
_LLAMA3_DEBUG_PRINTED = False
_QWEN2_DEBUG_PRINTED = False

@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="meta-llama/Meta-Llama-3-8B-Instruct")
    version: str = field(default="llama3")
    num_domains: int = field(default=3, metadata={"help": "融合的领域数量"})
    num_soft_tokens: int = field(default=1, metadata={"help": "Soft token数量 (用于消融实验)"})
    pretrain_domain_projector: Optional[str] = field(default=None) # 兼容保留
    stage1_adapter_path: Optional[str] = field(default=None, metadata={"help": "Stage 1 训练好的 adapter 权重路径"})

@dataclass
class DataArguments:
    data_path: str = field(default=None, metadata={"help": "训练数据JSON路径"})
    domain_features_path: str = field(default=None, metadata={"help": "领域特征PT路径 (256维GNN向量)"})
    similarity_threshold: float = field(default=0.6, metadata={"help": "领域相似度阈值"})

@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    remove_unused_columns: bool = field(default=False)
    model_max_length: int = field(default=2048)
    tune_domain_adapter: bool = field(default=True)
    
    lora_enable: bool = field(default=False)
    lora_r: int = field(default=64)
    lora_alpha: int = field(default=16)
    lora_dropout: float = field(default=0.05)
    lora_target_modules: str = field(default="q_proj,v_proj,k_proj,o_proj,gate_proj,up_proj,down_proj")

def preprocess_domain_features(sources: Sequence[str], domain_cfg: dict) -> Sequence[str]:
    for source in sources:
        domain_name = source[0].get('domain', 'Unknown')
        
        for sentence in source:
            if sentence["from"] == "human":
                original_question = sentence["value"].replace("<DOMAIN_FEATURE>", "").strip()
                
                simplified_prompt = (
                    f"Analyze the domain keywords, entity-intent distributions, pragmatic styles, and personalization patterns encoded in the special token "
                    f"to generate a response tailored to the {domain_name} domain.\n"
                    f"Query: {original_question}\n"
                    f"Context: <DOMAIN_FEATURE>"
                )

                if domain_cfg.get('use_domain_start_end', True):
                    simplified_prompt = simplified_prompt.replace(
                        "<DOMAIN_FEATURE>",
                        f"{DEFAULT_DOMAIN_START_TOKEN}{DEFAULT_DOMAIN_TOKEN}{DEFAULT_DOMAIN_END_TOKEN}"
                    )
                
                sentence["value"] = simplified_prompt
    
    return sources

def preprocess_llama3(sources: Sequence[Sequence[Dict]], tokenizer: transformers.PreTrainedTokenizer) -> Dict:

    global _LLAMA3_DEBUG_PRINTED
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    conversations = []
    for source in sources:
        conversation = ""
        for turn in source:
            role = turn["from"]
            content = turn["value"]
            if role == "human":
                conversation += f"<|start_header_id|>user<|end_header_id|>\n\n{content}<|eot_id|>"
            elif role == "assistant": 
                conversation += f"<|start_header_id|>assistant<|end_header_id|>\n\n{content}<|eot_id|>"
        conversations.append(conversation)
    
    input_ids = tokenizer(
        conversations,
        return_tensors="pt",
        padding="longest",
        max_length=tokenizer.model_max_length,
        truncation=True,
    ).input_ids
    
    targets = input_ids.clone()
    
    for i, (conversation, input_id_seq, target) in enumerate(zip(conversations, input_ids, targets)):

        parts = conversation.split("<|start_header_id|>assistant<|end_header_id|>")
        
        if len(parts) > 1:

            user_part = parts[0] + "<|start_header_id|>assistant<|end_header_id|>\n\n"

            user_tokens = tokenizer(user_part, add_special_tokens=False).input_ids
            user_len = len(user_tokens)
            
            target[:user_len] = IGNORE_INDEX

            if i == 0 and not _LLAMA3_DEBUG_PRINTED:
                print(f"\n{'='*60}")
                print(f"[Label Masking] First batch statistics:")
                print(f"  Total tokens: {len(input_id_seq)}")
                print(f"  User tokens (IGNORED): {user_len}")
                print(f"  Assistant tokens (TRAINED): {len(input_id_seq) - user_len}")
                print(f"  Training ratio: {(len(input_id_seq) - user_len) / len(input_id_seq) * 100:.1f}%")
                print(f"{'='*60}\n")
                _LLAMA3_DEBUG_PRINTED = True
        else:
            target[:] = IGNORE_INDEX
            if i == 0 and not _LLAMA3_DEBUG_PRINTED:
                print(f"[WARNING] First sample has no assistant response!")
                _LLAMA3_DEBUG_PRINTED = True
    
    return dict(input_ids=input_ids, labels=targets)

def preprocess_qwen2(sources: Sequence[Sequence[Dict]], tokenizer: transformers.PreTrainedTokenizer) -> Dict:
    conversations = []
    for source in sources:
        conversation = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        for turn in source:
            role = turn["from"]
            content = turn["value"]
            if role == "human":
                conversation += f"<|im_start|>user\n{content}<|im_end|>\n"
            elif role == "assistant":
                conversation += f"<|im_start|>assistant\n{content}<|im_end|>\n"
        conversations.append(conversation)
    
    input_ids = tokenizer(
        conversations,
        return_tensors="pt",
        padding="longest",
        max_length=tokenizer.model_max_length,
        truncation=True,
    ).input_ids
    
    targets = input_ids.clone()
    
    for conversation, target in zip(conversations, targets):
        parts = conversation.split("<|im_start|>assistant\n")
        if len(parts) > 1:
            user_part = parts[0] + "<|im_start|>assistant\n"
            user_len = len(tokenizer(user_part).input_ids)
            target[:user_len] = IGNORE_INDEX
            
    return dict(input_ids=input_ids, labels=targets)


class CustomTrainer(Trainer):

    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        if self.args.tune_domain_adapter:
            adapter_state = {
                'domain_encoder': self.model.get_model().domain_encoder.state_dict(),
                'domain_projector': self.model.get_model().domain_projector.state_dict(),
            }
            torch.save(adapter_state, os.path.join(output_dir, 'multidomain_adapter.bin'))

            torch.save(self.args, os.path.join(output_dir, "training_args.bin"))

            self.tokenizer.save_pretrained(output_dir)
        else:
            super()._save(output_dir, state_dict)


class MultiDomainDataset(Dataset):
    def __init__(self, data_path, features_path, tokenizer, num_domains=3, domain_cfg=None, similarity_threshold=0.6):
        self.tokenizer = tokenizer
        self.num_domains = num_domains
        self.domain_cfg = domain_cfg or {}
        
        # Load domain features (GNN Embeddings V2)
        print(f"Loading domain features (.pt) from {features_path}...")
        try:
            # We expect a .pt file with {"embeddings": tensor [20, 256], "domain_names": [...]}
            data_pkg = torch.load(features_path, map_location='cpu') # Load to CPU
            
            if 'domains' in data_pkg:
                self.domain_names = data_pkg["domains"]
            else:
                self.domain_names = data_pkg.get("domain_names", [])

            if 'z' in data_pkg:
                self.domain_features_matrix = data_pkg["z"]
            else:
                self.domain_features_matrix = data_pkg.get("embeddings", None)

            if self.domain_features_matrix is None:
                raise ValueError("Could not find 'z' or 'embeddings' in .pt file")

            # Map name -> index
            self.domain_to_idx = {name: i for i, name in enumerate(self.domain_names)}
            print(f"Loaded {len(self.domain_names)} domains (Dim={self.domain_features_matrix.shape[1]})")
            
        except Exception as e:
            print(f"Error loading {features_path}: {e}")
            raise

        # Load Training Data
        print(f"Loading training data from {data_path}...")
        with open(data_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
            
        # We process data to add <DOMAIN_FEATURE> placeholder
        # Note: preprocess_stage1_data_v2.py already added placeholders in "value".
        # But we need to ensure structure matches.
        # Our raw_data is list of dicts: {"domain": "Fitness", "conversations": [{"from":..., "value":...}, ...]}
        # MultiDomainDataset logic expects:
        # self.sources = preprocess_domain_features(...)
        
        # We need to wrap each conversation in the structure expected by preprocess_llama3:
        # List of Turns. And sources is a sequence of *conversations*.
        
        self.sources = []
        for item in raw_data:
            # item["conversations"] is a list of turns [{"from": "human", "value": "..."}, ...]
            # We augment it with 'domain' key for preprocess_domain_features if needed
            # But wait, preprocess_domain_features expects list of dicts where first dict has 'domain'.
            
            conv = item["conversations"]
            if conv:
                conv[0]['domain'] = item['domain'] # Inject domain info
                self.sources.append(conv)
                
        # Now apply preprocess_domain_features to replace <DOMAIN_FEATURE> with special tokens
        self.sources = preprocess_domain_features(self.sources, self.domain_cfg)

    def __len__(self):
        return len(self.sources)

    def get_neighbors(self, target_domain):
        """
        Find K-1 nearest neighbors for target_domain based on Cosine Similarity of 256-dim embeddings.
        Returns:
            features: [K, 256] (Index 0 is target)
            weights: [K] normalized weights
        """
        if target_domain not in self.domain_to_idx:
            # Fallback for unknown
            target_idx = 0
        else:
            target_idx = self.domain_to_idx[target_domain]
            
        target_vec = self.domain_features_matrix[target_idx].unsqueeze(0) # [1, 256]
        
        # Calculate Cosine Sim with all domains
        all_feats = self.domain_features_matrix
        sims = torch.nn.functional.cosine_similarity(target_vec, all_feats) # [20]
        
        # Top-K (K=num_domains)
        k = min(self.num_domains, len(self.domain_names))
        topk_vals, topk_indices = torch.topk(sims, k=k)
        
        # Ensure target is at index 0
        neighbor_feats = [self.domain_features_matrix[target_idx]]
        neighbor_weights = [1.0]
        
        count = 1
        for val, idx in zip(topk_vals, topk_indices):
            if count >= k: break
            if idx.item() == target_idx: continue
            
            neighbor_feats.append(self.domain_features_matrix[idx])
            neighbor_weights.append(val.item())
            count += 1
            
        # Stack
        features = torch.stack(neighbor_feats) # [K, 256]
        weights = torch.tensor(neighbor_weights)
        
        # Normalize weights
        weights = weights / weights.sum()
        
        return features, weights

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        source = self.sources[i] # List of turns
        
        domain_name = source[0].get('domain', 'Unknown')
        
        # Get Features [K, 256]
        domain_features, domain_weights = self.get_neighbors(domain_name)
        
        return dict(
            conversation_source=source, 
            domain_features=domain_features,
            domain_weights=domain_weights
        )

@dataclass
class MultiDomainDataCollator:
    tokenizer: transformers.PreTrainedTokenizer
    
    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        # Extract sources
        sources = []
        domain_features_list = []
        domain_weights_list = []
        
        for instance in instances:
            sources.append(instance["conversation_source"]) 
            domain_features_list.append(instance["domain_features"])
            domain_weights_list.append(instance["domain_weights"])
            
        # Preprocess text (Tokenization)
        # Using Llama3 preprocessor (assuming only Llama3 used for now)
        data_dict = preprocess_llama3(sources, self.tokenizer)
        
        # Stack features
        batch_features = torch.stack(domain_features_list) # [B, K, 256]
        batch_weights = torch.stack(domain_weights_list)   # [B, K]
        
        return dict(
            input_ids=data_dict["input_ids"],
            labels=data_dict["labels"],
            attention_mask=data_dict["input_ids"].ne(self.tokenizer.pad_token_id),
            domain_features=batch_features,
            domain_weights=batch_weights
        )


def train():
    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    if training_args.bf16:
        torch_dtype = torch.bfloat16
    elif training_args.fp16:
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    if torch.npu.is_available():
        device = torch.device("npu:0")
        print("★ Using Huawei Ascend NPU for training")
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
        print("Using CUDA GPU for training")
    else:
        device = torch.device("cpu")
        print("Warning: Using CPU for training (slow)")

    print(f"Loading base model {model_args.model_name_or_path}...")
    is_qwen = "qwen" in model_args.model_name_or_path.lower()
    
    if is_qwen:
        from transformers import Qwen2ForCausalLM
        DomainModelClass = MultiDomainQwen2ForCausalLM
        DomainConfigClass = MultiDomainQwen2Config
        print("Detected Qwen2 model family")
    else:
        from transformers import LlamaForCausalLM
        DomainModelClass = MultiDomainLlamaForCausalLM
        DomainConfigClass = MultiDomainLlamaConfig
        print("Detected Llama model family")

    print(f"Loading {DomainModelClass.__name__} model (optimized single-pass loading)...")
    config = DomainConfigClass.from_pretrained(model_args.model_name_or_path)
    config.torch_dtype = torch_dtype
    config.domain_hidden_size = 256
    config.num_domains = model_args.num_domains
    config.num_soft_tokens = model_args.num_soft_tokens  # NEW: Pass to config
    
    print(f"✓ Model Configuration: num_domains={config.num_domains}, num_soft_tokens={config.num_soft_tokens}")
    
    model = DomainModelClass.from_pretrained(
        model_args.model_name_or_path,
        config=config,
        cache_dir=training_args.cache_dir,
        torch_dtype=torch_dtype,
        device_map={"": device}, 
        ignore_mismatched_sizes=True,
    )

    if torch.npu.is_available():
        torch.npu.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"✓ Model loaded to {device} (single-pass, direct device_map loading)")
    
    # Tokenizer
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",  
        use_fast=False,
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print(f"✓ Set tokenizer.pad_token = tokenizer.eos_token ({tokenizer.eos_token})")

    model.get_model().initialize_domain_modules(
        pretrain_domain_projector=model_args.pretrain_domain_projector
    )
    
    if training_args.tune_domain_adapter:

        model.requires_grad_(False)
        for p in model.get_model().domain_encoder.parameters():
            p.requires_grad = True
        for p in model.get_model().domain_projector.parameters():
            p.requires_grad = True
    
    model.initialize_domain_tokenizer(
        tokenizer=tokenizer,
        device=device,
        tune_domain_adapter=training_args.tune_domain_adapter
    )

    if model_args.stage1_adapter_path and os.path.exists(model_args.stage1_adapter_path):
        print('='*50)
        print(f'Loading Stage 1 Adapter from: {model_args.stage1_adapter_path}')
        
        s1_state_dict = torch.load(model_args.stage1_adapter_path, map_location='cpu')

        current_model = model.get_model()

        try:
          
            if 'domain_encoder' in s1_state_dict:
                current_model.domain_encoder.load_state_dict(s1_state_dict['domain_encoder'])
                current_model.domain_projector.load_state_dict(s1_state_dict['domain_projector'])
                print("✓ Successfully loaded weights from dict format (domain_encoder/projector)")
            else:
                filtered_dict = {k.replace('model.', ''): v for k, v in s1_state_dict.items() 
                               if 'domain_encoder' in k or 'domain_projector' in k}
                if filtered_dict:
                    current_model.load_state_dict(filtered_dict, strict=False)
                    print(f"✓ Successfully loaded {len(filtered_dict)} keys from state_dict")
                else:
                    print("Warning: No matching keys found in Stage 1 checkpoint!")
        except Exception as e:
            print(f"Error loading Stage 1 weights: {e}")
            print("Proceeding with random initialization (Look out for poor performance!)")
        print('='*50)
    
    if training_args.lora_enable:
        from peft import LoraConfig, get_peft_model, TaskType
        
        lora_config = LoraConfig(
            r=training_args.lora_r,
            lora_alpha=training_args.lora_alpha,
            target_modules=training_args.lora_target_modules.split(','),
            lora_dropout=training_args.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            
        )
        
        model = get_peft_model(model, lora_config)
        
        print("Re-enabling gradients for Domain Adapter after LoRA init...")
        for p in model.base_model.model.get_model().domain_encoder.parameters():
            p.requires_grad = True
        for p in model.base_model.model.get_model().domain_projector.parameters():
            p.requires_grad = True
            
        model.print_trainable_parameters()
    
    domain_cfg = dict(use_domain_start_end=True)
    train_dataset = MultiDomainDataset(
        data_path=data_args.data_path,
        features_path=data_args.domain_features_path,
        tokenizer=tokenizer,
        num_domains=model_args.num_domains,
        domain_cfg=domain_cfg,
        similarity_threshold=data_args.similarity_threshold
    )
    
    data_collator = MultiDomainDataCollator(tokenizer=tokenizer)
    
    # Trainer
    trainer = CustomTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=None,
        data_collator=data_collator
    )
    
    if training_args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        if hasattr(model, 'enable_input_require_grads'):
            model.enable_input_require_grads()
        print("★ Gradient Checkpointing enabled & use_cache set to False")
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")
    
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    
    trainer.save_state()
    
    if training_args.tune_domain_adapter:
        trainer.save_model(training_args.output_dir)
        print(f"✓ Saved multi-domain adapter to {training_args.output_dir}/multidomain_adapter.bin")
    else:
        trainer.save_model(output_dir=training_args.output_dir)


if __name__ == "__main__":
    train()
