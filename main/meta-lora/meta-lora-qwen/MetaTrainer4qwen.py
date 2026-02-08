
import torch
import torch.nn as nn
from torch.func import functional_call, grad
from peft import get_peft_model, LoraConfig, TaskType

class MetaLoRATrainer:
    def __init__(self, base_model, token_manager, config):
        self.config = config
        self.token_manager = token_manager

        self.model_dtype = next(base_model.parameters()).dtype
        print(f"[MetaTrainer] Model dtype: {self.model_dtype}")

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

        # Llama 3: model.model.embed_tokens
        self.embed_tokens = self.model.get_input_embeddings()

    def get_compute_loss_func(self, soft_token):

        def compute_loss(params, buffers, input_ids, attention_mask, labels):

            inputs_embeds = self.embed_tokens(input_ids)

            if soft_token is not None:

                if soft_token.dtype != inputs_embeds.dtype:
                    soft_token = soft_token.to(dtype=inputs_embeds.dtype)
                
                # soft_token: [1, 1, Dim] -> expand to [Batch, 1, Dim]
                batch_size = inputs_embeds.shape[0]
                st_expanded = soft_token.expand(batch_size, -1, -1)
                
                # Concat
                inputs_embeds = torch.cat([st_expanded, inputs_embeds], dim=1)
                
                # Expand Mask (Prefix 设为 1)
                ones = torch.ones((batch_size, st_expanded.shape[1]), device=input_ids.device, dtype=attention_mask.dtype)
                attention_mask = torch.cat([ones, attention_mask], dim=1)
                
                # Expand Labels (Prefix 设为 -100 Ignored)
                ignores = torch.full((batch_size, st_expanded.shape[1]), -100, device=input_ids.device, dtype=labels.dtype)
                labels = torch.cat([ignores, labels], dim=1)

            outputs = functional_call(
                self.model, 
                (params, buffers), 
                args=(), 
                kwargs={
                    "inputs_embeds": inputs_embeds,
                    "attention_mask": attention_mask,
                    "labels": labels
                }
            )
            
            return outputs.loss

        return compute_loss

    def meta_step(self, domain_name, support_batch, query_batch, metadata=None, return_details=False):

        try:
            soft_token, st_info = self.token_manager.get_domain_soft_token(domain_name, return_info=True)
        except Exception as e:
            print(f"!!! Error calling get_domain_soft_token for domain '{domain_name}': {e}")
            import traceback
            traceback.print_exc()

            soft_token = None
            st_info = {"domain": domain_name, "error": str(e)}
        
        # Append soft-token info to metadata if provided
        if metadata is not None:
            metadata['soft_token_info'] = st_info

        params = dict(self.model.named_parameters())
        buffers = dict(self.model.named_buffers())

        loss_fn = self.get_compute_loss_func(soft_token)
        
        # 4. Inner Loop (Support Set Adaptation)
        fast_params = params
        
        # MAML Loop
        for step in range(self.config.inner_steps):

            is_create_graph = True 

            support_loss = loss_fn(fast_params, buffers, **support_batch)

            trainable_keys = []
            trainable_values = []
            for k, v in fast_params.items():
                if v.requires_grad:
                    trainable_keys.append(k)
                    trainable_values.append(v)
            
            if not trainable_values:
                raise RuntimeError("No trainable parameters found for Inner Loop optimization!")


            grads = torch.autograd.grad(
                support_loss,
                trainable_values, 
                create_graph=is_create_graph,
                allow_unused=True 
            )

            if not is_create_graph:
                support_loss.detach_()
                del support_loss

            new_params = {}
            grad_dict = dict(zip(trainable_keys, grads))
            
            for name, p in fast_params.items():
                if name in grad_dict and grad_dict[name] is not None:

                    new_params[name] = p - self.config.inner_lr * grad_dict[name]
                else:
                    new_params[name] = p
            
            fast_params = new_params
            
        query_loss = loss_fn(fast_params, buffers, **query_batch)
        

        reg_loss_value = 0.0
        if self.config.use_pac_bayes:
            reg_loss = 0.0
            
            # org_params = params (Current Meta Parameters)
            # adapted_params = fast_params (After Inner Loop)
            for k, adapted_v in fast_params.items():
                if k in params and adapted_v.requires_grad:
                    org_v = params[k]
                    
                    # L2 Penalty / Proximal Term: || theta' - theta ||^2
                    diff = adapted_v - org_v
                    
                    # Adaptive weighting for A vs B matrices (Feature vs Output)
                    weight = 1.0
                    if self.config.pac_adaptive:
                        # LoRA A (Input, Feature Extraction) -> Higher stability required -> Higher Penalty
                        if "lora_A" in k: 
                            weight = 2.0 
                        # LoRA B (Output, Task Adaptation) -> More flexibility allowed -> Lower Penalty
                        elif "lora_B" in k:
                            weight = 0.5
                            
                    reg_loss += weight * torch.sum(diff ** 2)
            
            reg_loss_value = (self.config.pac_lambda * reg_loss).item()
            
            # Combine
            # lambda * reg
            total_loss = query_loss + self.config.pac_lambda * reg_loss
        else:
            total_loss = query_loss
        
        # [Upgrade] Return detailed breakdown if requested
        if return_details:
            return {
                "total_loss": total_loss,
                "query_loss": query_loss.item(),
                "reg_loss": reg_loss_value
            }
        
        return total_loss
