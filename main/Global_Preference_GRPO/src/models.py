import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel
from peft import get_peft_model, LoraConfig, TaskType

class GlobalPreferenceExtractor(nn.Module):
    """
    The Policy Model (pi_phi).
    Wraps a base model with LoRA for efficient training.
    """
    def __init__(self, model_name_or_path, device='cuda', use_lora=True):
        super().__init__()
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        
        # Load Base Model in FP32 for NPU stability
        base_model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, 
            torch_dtype=torch.float32
        ).to(device)
        
        # Ensure pad token is set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            base_model.config.pad_token_id = base_model.config.eos_token_id
            
        if use_lora:
            peft_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                inference_mode=False,
                r=8,
                lora_alpha=32,
                lora_dropout=0.1,
                target_modules=['q_proj', 'v_proj']
            )
            self.model = get_peft_model(base_model, peft_config)
            self.model.print_trainable_parameters()
        else:
            self.model = base_model

    def forward(self, input_ids, attention_mask=None, labels=None):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

    def generate_summary(self, history_texts, max_new_tokens=300, num_return_sequences=1):
        """
        Generates preference summary 'z'.
        Returns: 
           text_list: List[str] of generated summaries (Cleaned)
           raw_prompts: List[str] used prompt text
        """
        system_prompt = (
            'You are a Global Preference Extractor.\n'
            'Output MUST follow the exact format GP_CORE / GP_FLEX.\n'
            'DO NOT mention domain names.'
        )
        
        user_template = '[EVIDENCE]\n{history_block}\n\n[TASK]\nProduce extracted preferences.\n'

        prompts = []
        for h in history_texts:
            if hasattr(self.tokenizer, 'apply_chat_template'):
                messages = [{'role': 'system', 'content': system_prompt}, {'role': 'user', 'content': user_template.format(history_block=h)}]
                prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            else:
                prompt = f'System:\n{system_prompt}\n\nUser:\n{user_template.format(history_block=h)}\n\nAssistant:'
            prompts.append(prompt)
        
        inputs = self.tokenizer(prompts, return_tensors='pt', padding=True, truncation=True, max_length=2048).to(self.device)
        prompt_len = inputs.input_ids.shape[1]
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_return_sequences=num_return_sequences,
                do_sample=True,
                top_p=0.9,
                temperature=0.7,
                pad_token_id=self.tokenizer.pad_token_id
            )
        
        generated_sequences = []
        
        # outputs shape: [batch_size * num_return_sequences, seq_len]
        # Prompts are implicitly repeated in outputs
        for output in outputs:
            # Decode only the new tokens (slicing from prompt_len)
            generated_text = self.tokenizer.decode(output[prompt_len:], skip_special_tokens=True)
            generated_sequences.append(generated_text)
            
        return generated_sequences, prompts

    def compute_log_probs(self, input_ids, attention_mask, response_start_indices):
        """
        Computes log probabilities ONLY for the response formulation.
        input_ids: [batch, seq_len] (contains prompt + response)
        response_start_indices: [batch] (index where response starts)
        """
        logits = self.model(input_ids, attention_mask=attention_mask).logits
        logits = logits[:, :-1, :] # Shift right
        labels = input_ids[:, 1:]
        
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        token_log_probs = torch.gather(log_probs, -1, labels.unsqueeze(-1)).squeeze(-1)
        
        mask = torch.zeros_like(token_log_probs)
        for i, start_idx in enumerate(response_start_indices):
            # start_idx is in original space. shift space is -1
            shifted_start = max(0, start_idx - 1)
            mask[i, shifted_start:] = 1.0
            
        padding_mask = attention_mask[:, 1:]
        final_mask = mask * padding_mask
        
        # Sum log probs for the sequence
        sequence_log_prob = (token_log_probs * final_mask).sum(dim=-1)
        
        return sequence_log_prob

class DomainClassifier(nn.Module):
    def __init__(self, num_domains, model_name='distilbert-base-uncased', device='cuda', load_path=None):
        super().__init__()
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        self.encoder = AutoModel.from_pretrained(model_name)
        self.hidden_size = self.encoder.config.hidden_size
        
        self.projector = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, 128)
        )
        self.classifier = nn.Linear(self.hidden_size, num_domains)
        self.to(device)
        
        if load_path:
            state_dict = torch.load(load_path, map_location=device)
            self.load_state_dict(state_dict, strict=False)
            # print(f'Loaded Domain Classifier from {load_path}')
        
        self.model = self 

    def forward(self, summaries):
        inputs = self.tokenizer(summaries, return_tensors='pt', padding=True, truncation=True, max_length=512).to(self.device)
        outputs = self.encoder(**inputs)
        cls_emb = outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(cls_emb)
        return logits

    def get_entropy(self, summaries):
        self.eval()
        with torch.no_grad():
            logits = self.forward(summaries)
            probs = torch.softmax(logits, dim=-1)
            log_probs = torch.log_softmax(logits, dim=-1)
            entropy = -torch.sum(probs * log_probs, dim=-1)
        return entropy

class DownstreamLLM:
    def __init__(self, model_obj, tokenizer, device='cuda'):
        # Reuse existing model object (Reference/Policy Base)
        self.device = device
        self.tokenizer = tokenizer
        self.model = model_obj 

    def get_log_prob(self, query, summary, response):
        if summary:
            prompt = f'Context: {summary}\nUser: {query}\nAssistant: '
        else:
            prompt = f'User: {query}\nAssistant: '
            
        full_text = prompt + response
        inputs = self.tokenizer(full_text, return_tensors='pt', truncation=True).to(self.device)
        prompt_tokens = self.tokenizer(prompt, return_tensors='pt').input_ids
        prompt_len = prompt_tokens.shape[1]
        
        with torch.no_grad():
            outputs = self.model(inputs.input_ids, attention_mask=inputs.attention_mask)
            logits = outputs.logits[:, :-1, :]
            labels = inputs.input_ids[:, 1:]
            
            loss_fct = nn.CrossEntropyLoss(reduction='none')
            token_losses = loss_fct(logits.transpose(1, 2), labels)
            
            mask = torch.zeros_like(token_losses)
            start_idx = max(0, prompt_len - 1)
            mask[:, start_idx:] = 1.0
            
            nll = (token_losses * mask).sum()
            
        return -nll.item()
