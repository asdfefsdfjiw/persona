
import torch
import torch.nn as nn
from peft import get_peft_model, LoraConfig, TaskType

class MetaLoRATrainer:
    def __init__(self, base_model, token_manager, config):
        self.config = config
        self.token_manager = token_manager
        self.device = config.device
        
        # Setup LoRA
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=config.lora_target_modules
        )
        # Apply LoRA
        self.model = get_peft_model(base_model, peft_config)
        self.model.print_trainable_parameters()

        self.lora_keys = [n for n, p in self.model.named_parameters() if p.requires_grad]
        
        self.embed_tokens = self.model.get_input_embeddings()
        
        # Debug counter
        self._debug_count = 0

    def _prepare_inputs_with_soft_token(self, batch, soft_token):

        input_ids = batch['input_ids']
        attention_mask = batch['attention_mask']
        labels = batch['labels']
        
        # Embedding lookup
        inputs_embeds = self.embed_tokens(input_ids)
        
        if soft_token is not None:
            batch_size = inputs_embeds.shape[0]
            st_expanded = soft_token.expand(batch_size, -1, -1)
            
            # Concat Soft Token as prefix
            inputs_embeds = torch.cat([st_expanded, inputs_embeds], dim=1)
            
            # Expand attention mask
            ones = torch.ones((batch_size, st_expanded.shape[1]), 
                            device=input_ids.device, dtype=attention_mask.dtype)
            attention_mask = torch.cat([ones, attention_mask], dim=1)
            
            # Expand labels (prefix = -100, ignored)
            ignores = torch.full((batch_size, st_expanded.shape[1]), -100, 
                                device=input_ids.device, dtype=labels.dtype)
            labels = torch.cat([ignores, labels], dim=1)
        
        return inputs_embeds, attention_mask, labels

    def meta_step(self, domain_name, support_batch, query_batch, metadata=None, return_details=False):

        soft_token, st_info = self.token_manager.get_domain_soft_token(domain_name, return_info=True)
        
        if metadata is not None:
            metadata['soft_token_info'] = st_info
        

        original_lora_params = {}
        for n, p in self.model.named_parameters():
            if p.requires_grad:
                original_lora_params[n] = p.data.clone()

        for step in range(self.config.inner_steps):

            self.model.zero_grad()

            inputs_embeds, attention_mask, labels = self._prepare_inputs_with_soft_token(
                support_batch, soft_token
            )

            outputs = self.model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                labels=labels
            )
            support_loss = outputs.loss
            support_loss.backward()
            
            if self._debug_count < 3:
                grad_count = 0
                grad_norms = []
                for p in self.model.parameters():
                    if p.requires_grad and p.grad is not None:
                        grad_count += 1
                        grad_norms.append(p.grad.norm().item())
                avg_norm = sum(grad_norms) / len(grad_norms) if grad_norms else 0
                print(f"  [Inner Step {step+1}] Loss: {support_loss.item():.4f}, "
                      f"Grads: {grad_count}/448, AvgNorm: {avg_norm:.6f}")
            
            updated = 0
            with torch.no_grad():
                for p in self.model.parameters():
                    if p.requires_grad and p.grad is not None:
                        p.data = p.data - self.config.inner_lr * p.grad
                        updated += 1
            
            if self._debug_count < 3:
                print(f"  [Inner Step {step+1}] Updated: {updated}/448")
        

        query_inputs_embeds, query_attention_mask, query_labels = self._prepare_inputs_with_soft_token(
            query_batch, soft_token
        )
        
        query_outputs = self.model(
            inputs_embeds=query_inputs_embeds,
            attention_mask=query_attention_mask,
            labels=query_labels
        )
        query_loss = query_outputs.loss

        reg_loss_value = 0.0
        reg_loss = torch.tensor(0.0, device=self.device)
        
        if self.config.use_pac_bayes:
            param_count = 0
            diff_norms = []
            
            for n, p in self.model.named_parameters():
                if p.requires_grad and n in original_lora_params:
                    
                    diff = p - original_lora_params[n]
                    diff_norm = torch.norm(diff).item()
                    diff_norms.append(diff_norm)
                    
                    # Adaptive weighting
                    weight = 1.0
                    if self.config.pac_adaptive:
                        if "lora_A" in n:
                            weight = 2.0
                        elif "lora_B" in n:
                            weight = 0.5
                    

                    reg_loss = reg_loss + weight * torch.sum(diff ** 2)
                    param_count += 1
            
            reg_loss_value = (self.config.pac_lambda * reg_loss).item()

            if self._debug_count < 3:
                avg_diff = sum(diff_norms) / len(diff_norms) if diff_norms else 0
                max_diff = max(diff_norms) if diff_norms else 0
                non_zero = sum(1 for d in diff_norms if d > 1e-10)
                print(f"[PAC-Bayes] Params: {param_count}, Raw: {reg_loss.item():.2e}, "
                      f"Scaled: {reg_loss_value:.2e}")
                print(f"  Diff Stats: Avg={avg_diff:.2e}, Max={max_diff:.2e}, NonZero={non_zero}/{len(diff_norms)}")
                self._debug_count += 1
        
        # Total Loss
        total_loss = query_loss + self.config.pac_lambda * reg_loss

        with torch.no_grad():
            for n, p in self.model.named_parameters():
                if p.requires_grad and n in original_lora_params:
                    p.data = original_lora_params[n]

        if return_details:
            return {
                "total_loss": total_loss,
                "query_loss": query_loss.item(),
                "reg_loss": reg_loss_value,
                "use_pac_bayes": self.config.use_pac_bayes
            }
        
        return total_loss
