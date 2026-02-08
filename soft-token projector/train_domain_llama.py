import os
import copy
from dataclasses import dataclass, field
import json
import logging
import pathlib
import pickle
from typing import Dict, Optional, Sequence, List

import torch
import transformers
from torch.utils.data import Dataset
from transformers import Trainer

import sys
sys.path.append(os.path.dirname(__file__))
from Domain_Llama import DomainLlamaForCausalLM, DomainLlamaConfig
from Domain_Qwen2 import DomainQwen2ForCausalLM, DomainQwen2Config
from Domain_Llama import DEFAULT_DOMAIN_TOKEN, DEFAULT_DOMAIN_START_TOKEN, DEFAULT_DOMAIN_END_TOKEN


IGNORE_INDEX = -100
DEFAULT_PAD_TOKEN = "[PAD]"
DEFAULT_EOS_TOKEN = "</s>"
DEFAULT_BOS_TOKEN = "<s>"
DEFAULT_UNK_TOKEN = "<unk>"


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="meta-llama/Meta-Llama-3-8B-Instruct")
    version: Optional[str] = field(default="llama3")
    freeze_backbone: bool = field(default=False)
    tune_domain_adapter: bool = field(default=False)
    domain_encoder: Optional[str] = field(default="DomainFeatureEncoder")
    pretrain_domain_projector: Optional[str] = field(default=None)
    use_domain_start_end: bool = field(default=True)


@dataclass
class DataArguments:
    data_path: str = field(default=None, metadata={})
    domain_features_path: str = field(default=None, metadata={})
    lazy_preprocess: bool = field(default=True)


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    remove_unused_columns: bool = field(default=False)
    freeze_domain_adapter: bool = field(default=False)
    model_max_length: int = field(default=2048, metadata={})
    
    # LoRA相关（可选）
    lora_enable: bool = field(default=False)
    lora_r: int = field(default=64)
    lora_alpha: int = field(default=16)
    lora_dropout: float = field(default=0.05)
    lora_target_modules: str = field(default="q_proj,v_proj,k_proj,o_proj,gate_proj,up_proj,down_proj")


def smart_tokenizer_and_embedding_resize(
    special_tokens_dict: Dict,
    tokenizer: transformers.PreTrainedTokenizer,
    model: transformers.PreTrainedModel,
):
    num_new_tokens = tokenizer.add_special_tokens(special_tokens_dict)
    model.resize_token_embeddings(len(tokenizer))

    if num_new_tokens > 0:
        input_embeddings = model.get_input_embeddings().weight.data
        output_embeddings = model.get_output_embeddings().weight.data

        input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
        output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)

        input_embeddings[-num_new_tokens:] = input_embeddings_avg
        output_embeddings[-num_new_tokens:] = output_embeddings_avg


def preprocess_domain_features(sources: Sequence[str], domain_cfg: dict) -> Sequence[str]:

    for source in sources:
        domain_desc = source[0].get('domain_description', {})
        domain_name = source[0].get('domain', 'Unknown')
        
        for sentence in source:
            if sentence["from"] == "human":
                original_question = sentence["value"].replace("<DOMAIN_FEATURE>", "").strip()

                enhanced_prompt = f"""In the {domain_name} domain, characterized by:
- Entity focus: {domain_desc.get('entity_focus', 'general topics')}
- Primary user intent pattern: {domain_desc.get('primary_intent', 'information seeking')}
- Personalization style: {domain_desc.get('personalization_style', 'standard responses')}
- Personalization level: {domain_desc.get('personalization_level', 'moderate')}
- Core domain characteristics: {domain_desc.get('key_characteristics', 'diverse user needs')}

The domain encoder processes these characteristics into <DOMAIN_FEATURE>, representing the domain's unique patterns.

{{HISTORY_PLACEHOLDER}}

Current Question: {original_question} <DOMAIN_FEATURE>

The response should feel as if it were produced by an assistant deeply familiar with this domain’s communication norms, audience expectations, and practical use cases.
Do not mention domain statistics, feature vectors, or the existence of <DOMAIN_FEATURE> in the answer."""

                if domain_cfg.get('include_history', False):
             
                    history_text = sentence.get('history', '')
                    enhanced_prompt = enhanced_prompt.replace('{HISTORY_PLACEHOLDER}', f"Previous Conversation:\n{history_text}\n")
                else:
            
                    enhanced_prompt = enhanced_prompt.replace('{HISTORY_PLACEHOLDER}\n\n', '')
    
                if domain_cfg['use_domain_start_end']:
                    enhanced_prompt = enhanced_prompt.replace(
                        "<DOMAIN_FEATURE>",
                        f"{DEFAULT_DOMAIN_START_TOKEN}{DEFAULT_DOMAIN_TOKEN}{DEFAULT_DOMAIN_END_TOKEN}"
                    )
                
                sentence["value"] = enhanced_prompt
    
    return sources


def preprocess_llama3(
    sources: Sequence[Sequence[Dict]],
    tokenizer: transformers.PreTrainedTokenizer,
) -> Dict:
    conversations = []
    for source in sources:
        conversation = ""
        for turn in source:
            role = turn["from"]
            content = turn["value"]
            if role == "human":
                conversation += f"<|start_header_id|>user<|end_header_id|>\n\n{content}<|eot_id|>"
            elif role == "gpt":
                conversation += f"<|start_header_id|>assistant<|end_header_id|>\n\n{content}<|eot_id|>"
        conversations.append(conversation)
    
    # Tokenize
    input_ids = tokenizer(
        conversations,
        return_tensors="pt",
        padding="longest",
        max_length=tokenizer.model_max_length,
        truncation=True,
    ).input_ids
    
    targets = input_ids.clone()

    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())

        parts = conversation.split("<|start_header_id|>assistant<|end_header_id|>")
        if len(parts) > 1:
            user_part = parts[0]
            user_len = len(tokenizer(user_part).input_ids)
            target[:user_len] = IGNORE_INDEX
    
def preprocess_qwen2(
    sources: Sequence[Sequence[Dict]],
    tokenizer: transformers.PreTrainedTokenizer,
) -> Dict:
    conversations = []
    for source in sources:
        conversation = ""
        conversation += "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        
        for turn in source:
            role = turn["from"]
            content = turn["value"]
            if role == "human":
                conversation += f"<|im_start|>user\n{content}<|im_end|>\n"
            elif role == "gpt":
                conversation += f"<|im_start|>assistant\n{content}<|im_end|>\n"
        conversations.append(conversation)
    
    # Tokenize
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


class LazyDomainDataset(Dataset):

    def __init__(
        self, 
        data_path: str,
        tokenizer: transformers.PreTrainedTokenizer,
        domain_cfg: dict,
        domain_features_path: str,
    ):
        super(LazyDomainDataset, self).__init__()
        logging.warning("Loading data...")

        with open(data_path, "r") as f:
            self.list_data_dict = json.load(f)

        with open(domain_features_path, 'rb') as f:
            self.domain_features_dict = pickle.load(f)

        domains_in_data = set([item['domain'] for item in self.list_data_dict])
        domains_in_features = set(self.domain_features_dict.keys())
        
        missing = domains_in_data - domains_in_features
        if missing:
            raise ValueError(f"Domains in data but not in features: {missing}")
        
        for item in self.list_data_dict:
            if 'domain_description' not in item:
                logging.warning(f"Item {item.get('id')} missing domain_description, using empty dict")
                item['domain_description'] = {}
    
        self.tokenizer = tokenizer
        self.domain_cfg = domain_cfg
        
        logging.warning(f"Loaded {len(self.list_data_dict)} examples")
        logging.warning(f"Loaded {len(self.domain_features_dict)} domain features")
        logging.warning(f"Domains: {list(domains_in_features)}")

    def __len__(self):
        return len(self.list_data_dict)

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        sources = self.list_data_dict[i]
        
        domain_name = sources.get("domain", None)
        domain_description = sources.get("domain_description", {}) 
        
        if domain_name is None:
            raise ValueError(f"Example {i} missing 'domain' field")
        
        if domain_name not in self.domain_features_dict:
            raise ValueError(f"Domain '{domain_name}' not found in features dict")
        domain_features = self.domain_features_dict[domain_name]
        
        if isinstance(i, int):
            sources = [sources]
        conversations_with_desc = [{
            'domain': domain_name,
            'domain_description': domain_description,  
            **conv
        } for conv in sources[0]["conversations"]]
    
        sources_processed = preprocess_domain_features(
            copy.deepcopy([conversations_with_desc]),  
            self.domain_cfg
        )
        
        # Tokenize
        if "llama" in self.tokenizer.name_or_path.lower():
            data_dict = preprocess_llama3(sources_processed, self.tokenizer)
        elif "qwen" in self.tokenizer.name_or_path.lower():
            data_dict = preprocess_qwen2(sources_processed, self.tokenizer)
        else:
            data_dict = preprocess_llama3(sources_processed, self.tokenizer)
        
        if isinstance(i, int):
            data_dict = dict(
                input_ids=data_dict["input_ids"][0],
                labels=data_dict["labels"][0]
            )
        
        data_dict['domain_features'] = torch.tensor(domain_features, dtype=torch.float32)
        
        return data_dict


@dataclass
class DataCollatorForDomainDataset(object):
    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels = tuple([instance[key] for instance in instances]
                                  for key in ("input_ids", "labels"))
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id)
        labels = torch.nn.utils.rnn.pad_sequence(
            labels, batch_first=True, padding_value=IGNORE_INDEX)
        
        batch = dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=input_ids.ne(self.tokenizer.pad_token_id),
        )
        
        domain_features = torch.stack([instance['domain_features'] for instance in instances])
        batch['domain_features'] = domain_features
        
        return batch


def make_supervised_data_module(
    tokenizer: transformers.PreTrainedTokenizer,
    data_args: DataArguments,
    domain_cfg: dict,
) -> Dict:
    train_dataset = LazyDomainDataset(
        tokenizer=tokenizer,
        data_path=data_args.data_path,
        domain_cfg=domain_cfg,
        domain_features_path=data_args.domain_features_path,
    )
    
    data_collator = DataCollatorForDomainDataset(tokenizer=tokenizer)
    
    return dict(
        train_dataset=train_dataset,
        eval_dataset=None,
        data_collator=data_collator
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
    
    print(f"Loading base model {model_args.model_name_or_path} to CPU...")
    
    is_qwen = "qwen" in model_args.model_name_or_path.lower()
    
    if is_qwen:
        from transformers import Qwen2ForCausalLM, Qwen2Config
        BaseModelClass = Qwen2ForCausalLM
        DomainModelClass = DomainQwen2ForCausalLM
        DomainConfigClass = DomainQwen2Config
        print("Detected Qwen2 model family")
    else:
        from transformers import LlamaForCausalLM, LlamaConfig
        BaseModelClass = LlamaForCausalLM
        DomainModelClass = DomainLlamaForCausalLM
        DomainConfigClass = DomainLlamaConfig
        print("Detected Llama model family")
    
    base_model = BaseModelClass.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        torch_dtype=torch_dtype,
        device_map="cpu", 
        low_cpu_mem_usage=True,  
    )
    
    print(f"Converting to {DomainModelClass.__name__} model on CPU...")
    config = DomainConfigClass.from_pretrained(model_args.model_name_or_path)
    config.torch_dtype = torch_dtype
    config.domain_hidden_size = 512  
    
    model = DomainModelClass(config)
    model.load_state_dict(base_model.state_dict(), strict=False)
    model.to(dtype=torch_dtype)
    
    del base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("✓ Model conversion complete, base_model memory released")
    
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token

    if model_args.domain_encoder is not None:
        model.get_model().initialize_domain_modules(
            domain_encoder_name=model_args.domain_encoder,
            pretrain_domain_projector=model_args.pretrain_domain_projector,
            fsdp=training_args.fsdp
        )
        
        model.get_domain_encoder().to(dtype=torch.float32, device=training_args.device)
        
        model.config.tune_domain_adapter = training_args.tune_domain_adapter = model_args.tune_domain_adapter
        
        if model_args.tune_domain_adapter:
            
            model.requires_grad_(False)
            for p in model.get_model().domain_encoder.parameters():
                p.requires_grad = True
            for p in model.get_model().domain_projector.parameters():
                p.requires_grad = True
        
        model.initialize_domain_tokenizer(
            use_domain_start_end=model_args.use_domain_start_end,
            tokenizer=tokenizer,
            device=training_args.device,
            tune_domain_adapter=model_args.tune_domain_adapter,
            pretrain_domain_projector=model_args.pretrain_domain_projector
        )

        if model_args.lora_enable:
            
            from peft import LoraConfig, get_peft_model, TaskType
            
            lora_config = LoraConfig(
                r=model_args.lora_r,
                lora_alpha=model_args.lora_alpha,
                target_modules=model_args.lora_target_modules.split(','),
                lora_dropout=model_args.lora_dropout,
                bias="none",
                task_type=TaskType.CAUSAL_LM,
                modules_to_save=["domain_encoder", "domain_projector"] 
            )
            
            model = get_peft_model(model, lora_config)
            
            model.print_trainable_parameters()
            
            for p in model.get_model().domain_encoder.parameters():
                p.requires_grad = True
            for p in model.get_model().domain_projector.parameters():
                p.requires_grad = True

    domain_cfg = dict(
        use_domain_start_end=model_args.use_domain_start_end
    )
    data_module = make_supervised_data_module(
        tokenizer=tokenizer,
        data_args=data_args,
        domain_cfg=domain_cfg
    )

    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        **data_module
    )

    if training_args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False 
        print("★ Gradient Checkpointing enabled & use_cache set to False")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")
    
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    
    trainer.save_state()
    model.config.save_pretrained(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)
    
    if training_args.tune_domain_adapter:
        adapter_state = {
            'domain_encoder': model.get_model().domain_encoder.state_dict(),
            'domain_projector': model.get_model().domain_projector.state_dict(),
        }
        torch.save(adapter_state, os.path.join(training_args.output_dir, 'domain_adapter.bin'))
        print(f"Saved domain adapter to {training_args.output_dir}/domain_adapter.bin")
    else:
        trainer.save_model(output_dir=training_args.output_dir)


if __name__ == "__main__":
    train()
