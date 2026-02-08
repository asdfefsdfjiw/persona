
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad
import copy

class MetaLoRATrainer:
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.lora_param_names = [n for n, p in self.model.named_parameters() if p.requires_grad]
        print(f"Meta-Learning will update {len(self.lora_param_names)} LoRA parameters.")

    def compute_loss(self, params, buffers, batch):

        input_ids = batch['input_ids']
        attention_mask = batch['attention_mask']
        labels = batch['labels']
        

        outputs = functional_call(self.model, (params, buffers), args=(), kwargs={
            'input_ids': input_ids,
            'attention_mask': attention_mask
        })
        
        logits = outputs.logits
        
        # Shift logits and labels for Causal LM loss
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)), 
            shift_labels.view(-1)
        )
        return loss

    def meta_step(self, support_batch, query_batch):

        meta_theta = dict(self.model.named_parameters())
        buffers = dict(self.model.named_buffers())

        fast_params = meta_theta
        
        for step in range(self.config.inner_steps):
            

            def compute_total_inner_loss(current_p):
                # A. Task Loss (Cross Entropy)
                task_loss = self.compute_loss(current_p, buffers, support_batch)
                
                # B. PAC-Bayes Regularization (Proximal Term)
                # L_reg = lambda * || phi - theta ||^2
                reg_loss = 0.0
                if getattr(self.config, 'use_pac_bayes', False):
                    for name, p_phi in current_p.items():
                        if name in self.lora_param_names and name in meta_theta:
                            p_theta = meta_theta[name]

                            diff_sq = (p_phi - p_theta).pow(2).sum()
                            
                            # [Innovation] Adaptive Layer-wise Weighting
                            scale = 1.0
                            if getattr(self.config, 'pac_adaptive', False):
                                # LoRA A (Features): Stronger constraint
                                if "lora_A" in name: 
                                    scale = 2.0
                                # LoRA B (Projections): Weaker constraint
                                elif "lora_B" in name:
                                    scale = 1.0
                                    
                            reg_loss += scale * diff_sq
                            
                    reg_loss = 0.5 * getattr(self.config, 'pac_lambda', 0.1) * reg_loss
                
                return task_loss + reg_loss

            grads = torch.autograd.grad(
                compute_total_inner_loss(fast_params), 
                fast_params.values(), 
                create_graph=True, 
                allow_unused=True
            )
            grad_dict = dict(zip(fast_params.keys(), grads))

            new_fast_params = {}
            for name, param in fast_params.items():
                if name in self.lora_param_names and grad_dict[name] is not None:
                    new_fast_params[name] = param - self.config.inner_lr * grad_dict[name]
                else:
                    new_fast_params[name] = param 
            
            fast_params = new_fast_params

        query_loss = self.compute_loss(fast_params, buffers, query_batch)
        
        return query_loss

    def evaluate(self, support_batch, query_batch):
        
        loss = self.meta_step(support_batch, query_batch)
        return loss.item()
