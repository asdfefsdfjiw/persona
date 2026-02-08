"""
Multi-Domain Training Script
支持多领域特征融合的训练脚本
进行了修改：添加NPU设备检测，移除CPU加载逻辑，优化显存管理
全部按照claude的指导来写
按照GPT的建议修改model_args.lora_enable为training_args.lora_enable
"""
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
    pretrain_domain_projector: Optional[str] = field(default=None)

@dataclass
class DataArguments:
    data_path: str = field(default=None, metadata={"help": "训练数据JSON路径"})
    domain_features_path: str = field(default=None, metadata={"help": "领域特征PKL路径"})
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
                    f"Analyze the entity, intent, and personalization characteristics encoded in the special token "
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


class MultiDomainDataset(Dataset):
    def __init__(self, data_path, features_path, tokenizer, num_domains=3, domain_cfg=None, similarity_threshold=0.6):
        self.tokenizer = tokenizer
        self.num_domains = num_domains
        self.domain_cfg = domain_cfg or {}
        self.similarity_threshold = similarity_threshold
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            logging.warning(f"Setting tokenizer.pad_token to eos_token: {self.tokenizer.eos_token}")
        
        
        logging.warning("Loading multi-domain data...")
        with open(data_path, "r") as f:
            self.data = json.load(f)
        with open(features_path, "rb") as f:
            self.features = pickle.load(f)
            
        for item in self.data:
            if 'domain_description' not in item:
                item['domain_description'] = {}
        
        self.domain_names = list(self.features.keys())
        
        for name in self.domain_names:
            feat = np.array(self.features[name], dtype=np.float32)
            feat[0] = feat[0] / 500.0
            
            if np.isnan(feat).any() or np.isinf(feat).any():
                logging.error(f"Feature for domain {name} contains NaN or Inf after normalization!")
                
            self.features[name] = feat
            
        self.feature_matrix = np.array([self.features[d] for d in self.domain_names])
        self.sim_matrix = cosine_similarity(self.feature_matrix)
        
        self.name2idx = {name: i for i, name in enumerate(self.domain_names)}
        
        logging.warning(f"Loaded {len(self.data)} examples from {len(self.domain_names)} domains")
        logging.warning(f"Multi-domain fusion: K={num_domains}, similarity_threshold={similarity_threshold}")

    def __len__(self):
        return len(self.data)

    def get_neighbors(self, target_domain):
        if target_domain not in self.name2idx:
            target_feat = self.features[target_domain]
            return np.array([target_feat] * self.num_domains), np.array([1.0] * self.num_domains)
            
        idx = self.name2idx[target_domain]
        sim_scores = self.sim_matrix[idx] 
        
        neighbor_indices = [idx]  
        neighbor_similarities = [1.0] 
        
        other_indices = [i for i in range(len(sim_scores)) if i != idx]
        other_sims = sim_scores[other_indices]
        
        sorted_order = np.argsort(other_sims)[::-1]
        
        for i in sorted_order:
            if len(neighbor_indices) >= self.num_domains:
                break
            
            actual_idx = other_indices[i]
            similarity = sim_scores[actual_idx]
            
            if similarity >= self.similarity_threshold:
                neighbor_indices.append(actual_idx)
                neighbor_similarities.append(similarity)
        
        while len(neighbor_indices) < self.num_domains:
            neighbor_indices.append(idx)
            neighbor_similarities.append(1.0)
        
        neighbor_features = [self.features[self.domain_names[i]] for i in neighbor_indices]
        
        neighbor_weights = np.array(neighbor_similarities, dtype=np.float32)
        
        exp_weights = np.exp(neighbor_weights * 2) 
        neighbor_weights = exp_weights / exp_weights.sum()
        
        return np.array(neighbor_features), neighbor_weights

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        item = self.data[i]
        domain = item['domain']
        
        features, weights = self.get_neighbors(domain)
        
        conversations_with_desc = [{
            'domain': domain,
            'domain_description': item.get('domain_description', {}),
            **conv
        } for conv in item["conversations"]]
        
        sources_processed = preprocess_domain_features(
            copy.deepcopy([conversations_with_desc]),
            self.domain_cfg
        )
        
        if "llama" in self.tokenizer.name_or_path.lower():
            data_dict = preprocess_llama3(sources_processed, self.tokenizer)
        elif "qwen" in self.tokenizer.name_or_path.lower():
            data_dict = preprocess_qwen2(sources_processed, self.tokenizer)
        else:
            data_dict = preprocess_llama3(sources_processed, self.tokenizer)
        
        return {
            "input_ids": data_dict["input_ids"][0],
            "labels": data_dict["labels"][0],
            "domain_features": torch.tensor(features, dtype=torch.float32),
            "domain_weights": torch.tensor(weights, dtype=torch.float32)
        }

@dataclass
class MultiDomainDataCollator:
    tokenizer: transformers.PreTrainedTokenizer
    
    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels = tuple([instance[key] for instance in instances]
                                  for key in ("input_ids", "labels"))
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id)
        labels = torch.nn.utils.rnn.pad_sequence(
            labels, batch_first=True, padding_value=IGNORE_INDEX)
        
        valid_labels = (labels != IGNORE_INDEX).sum().item()
        total_labels = labels.numel()
        if not hasattr(MultiDomainDataCollator, '_debug_collator'):
            MultiDomainDataCollator._debug_collator = True
            print(f"\n[DataCollator Debug]")
            print(f"  Batch size: {len(instances)}")
            print(f"  Padded shape: {labels.shape}")
            print(f"  Valid labels (not IGNORE): {valid_labels} / {total_labels} ({100*valid_labels/total_labels:.1f}%)")
            print(f"  Expected: Should be >0 for loss to work!\n")
        
        batch = dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=input_ids.ne(self.tokenizer.pad_token_id),
        )
        
        batch['domain_features'] = torch.stack([item['domain_features'] for item in instances])
        
        batch['domain_weights'] = torch.stack([item['domain_weights'] for item in instances])
        
        return batch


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
    config.domain_hidden_size = 512
    config.num_domains = model_args.num_domains
    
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
    
    if training_args.lora_enable:
        
        from peft import LoraConfig, get_peft_model, TaskType
        
        lora_config = LoraConfig(
            r=training_args.lora_r,
            lora_alpha=training_args.lora_alpha,
            target_modules=training_args.lora_target_modules.split(','),
            lora_dropout=training_args.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            modules_to_save=["domain_encoder", "domain_projector"]
        )
        
        model = get_peft_model(model, lora_config)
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
    trainer = Trainer(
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
        adapter_state = {
            'domain_encoder': model.get_model().domain_encoder.state_dict(),
            'domain_projector': model.get_model().domain_projector.state_dict(),
        }
        torch.save(adapter_state, os.path.join(training_args.output_dir, 'multidomain_adapter.bin'))
        print(f"✓ Saved multi-domain adapter to {training_args.output_dir}/multidomain_adapter.bin")
    else:
        trainer.save_model(output_dir=training_args.output_dir)


if __name__ == "__main__":
    train()
