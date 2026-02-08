from typing import List, Optional, Tuple, Union
import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss
from transformers import LlamaConfig, LlamaModel, LlamaForCausalLM, AutoConfig, AutoModelForCausalLM
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

from MultiDomain_Encoder import MultiDomainAttentionEncoder, MultiDomainEncoderConfig

DEFAULT_DOMAIN_TOKEN = "<DOMAIN_FEATURE>"
DEFAULT_DOMAIN_START_TOKEN = "<DOMAIN_start>"
DEFAULT_DOMAIN_END_TOKEN = "<DOMAIN_end>"

class MultiDomainLlamaConfig(LlamaConfig):
    model_type = "MultiDomainLlama"
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.domain_hidden_size = kwargs.get('domain_hidden_size', 512)
        self.domain_encoder = kwargs.get('domain_encoder', "MultiDomainAttentionEncoder")
        self.use_domain_proj = kwargs.get('use_domain_proj', True)
        self.num_domains = kwargs.get('num_domains', 3)
        self.num_soft_tokens = kwargs.get('num_soft_tokens', 1)  # NEW

        self.domain_feature_dim = kwargs.get('domain_feature_dim', 256) # V2: 256
        self.domain_dropout = kwargs.get('domain_dropout', 0.1)
        self.domain_num_heads = kwargs.get('domain_num_heads', 4)

class MultiDomainLlamaModel(LlamaModel):
    config_class = MultiDomainLlamaConfig

    def __init__(self, config: LlamaConfig):
        super(MultiDomainLlamaModel, self).__init__(config)
        self.domain_start_id = []
        self.domain_encoder = MultiDomainAttentionEncoder(config)
        
        self.domain_projector = nn.Linear(config.domain_hidden_size, config.hidden_size)

    def get_domain_encoder(self):
        return self.domain_encoder

    def initialize_domain_modules(self, pretrain_domain_projector=None):
        if pretrain_domain_projector is not None:
            projector_weights = torch.load(pretrain_domain_projector, map_location='cpu')
            self.domain_projector.load_state_dict(
                {k.split('.')[-1]: v for k, v in projector_weights.items()}
            )

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        domain_features: Optional[torch.FloatTensor] = None,  # [B, K, 37]
        domain_weights: Optional[torch.FloatTensor] = None,   # [B, K]
        return_dict: Optional[bool] = None,
        **kwargs
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        
        if domain_features is not None and (input_ids.shape[1] != 1 or self.training):
           
            fused_embedding = self.domain_encoder(domain_features, domain_weights)
            
            # Handle both single and multiple token outputs
            if len(fused_embedding.shape) == 2:
                # Single token: [B, 512]
                fused_embedding = fused_embedding.unsqueeze(1)  # [B, 1, 512]
            # else: Already [B, N, 512] for multiple tokens
            
            num_tokens = fused_embedding.shape[1]
            
            
            batch_size, n_tokens, hidden_dim = fused_embedding.shape
            fused_flat = fused_embedding.view(batch_size * n_tokens, hidden_dim)
            domain_proj_flat = self.domain_projector(fused_flat)
            domain_proj = domain_proj_flat.view(batch_size, n_tokens, -1)  # [B, N, 4096]

            new_input_embeds = []
            encoder_config = self.domain_encoder.config
            
            start_token_id = getattr(encoder_config, 'domain_start_token', None)
            end_token_id = getattr(encoder_config, 'domain_end_token', None)
            
            for batch_idx, (cur_input_ids, cur_input_embeds) in enumerate(zip(input_ids, inputs_embeds)):
                if start_token_id is not None:
                    domain_start_tokens = torch.where(cur_input_ids == start_token_id)[0]
                    if len(domain_start_tokens) > 0:
                        pos = domain_start_tokens[0]
                        seq_len = cur_input_embeds.shape[0]

                        if pos + 2 < seq_len:
                            # Insert all N soft tokens in place of the placeholder
                            cur_new_input_embeds = torch.cat([
                                cur_input_embeds[:pos + 1],      # Keep up to start token
                                domain_proj[batch_idx],          # Insert N soft tokens [N, 4096]
                                cur_input_embeds[pos + 2:]       # Keep from end token onwards
                            ], dim=0)
                        else:
                            cur_new_input_embeds = torch.cat([
                                cur_input_embeds[:pos + 1],
                                domain_proj[batch_idx]
                            ], dim=0)
                    else:
                        cur_new_input_embeds = cur_input_embeds
                else:
                    cur_new_input_embeds = cur_input_embeds
                new_input_embeds.append(cur_new_input_embeds)
            
            inputs_embeds = torch.stack(new_input_embeds, dim=0)
            
        return super(MultiDomainLlamaModel, self).forward(
            input_ids=None,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            **kwargs
        )

class MultiDomainLlamaForCausalLM(LlamaForCausalLM):
    config_class = MultiDomainLlamaConfig

    def __init__(self, config):
        super(LlamaForCausalLM, self).__init__(config)
        self.model = MultiDomainLlamaModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_model(self):
        return self.model
    
    def get_domain_encoder(self):
        return self.model.get_domain_encoder()

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        domain_features: Optional[torch.FloatTensor] = None,
        domain_weights: Optional[torch.FloatTensor] = None,
        return_dict: Optional[bool] = None,
        **kwargs
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            domain_features=domain_features,
            domain_weights=domain_weights,
            return_dict=return_dict,
            **kwargs
        )
        
        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)
        
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, self.config.vocab_size), shift_labels.view(-1))
            
            if not hasattr(MultiDomainLlamaForCausalLM, '_loss_debug'):
                MultiDomainLlamaForCausalLM._loss_debug = True
                valid_labels = (shift_labels != -100).sum().item()
                print(f"\n[Loss Calculation Debug]")
                print(f"  Logits shape: {shift_logits.shape}")
                print(f"  Labels shape: {shift_labels.shape}")
                print(f"  Valid labels: {valid_labels}")
                print(f"  Loss value: {loss.item()}")
                print(f"  Logits range: [{shift_logits.min():.4f}, {shift_logits.max():.4f}]")
                print(f"  Has NaN in logits: {torch.isnan(shift_logits).any()}")
                print(f"  Has Inf in logits: {torch.isinf(shift_logits).any()}\n")

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def initialize_domain_tokenizer(self, tokenizer, device, tune_domain_adapter=False):
    
        num_new_tokens = tokenizer.add_tokens(
            [DEFAULT_DOMAIN_TOKEN, DEFAULT_DOMAIN_START_TOKEN, DEFAULT_DOMAIN_END_TOKEN], 
            special_tokens=True
        )
        self.resize_token_embeddings(len(tokenizer))
        
        encoder_config = self.model.domain_encoder.config
        encoder_config.domain_start_token = tokenizer.convert_tokens_to_ids(DEFAULT_DOMAIN_START_TOKEN)
        encoder_config.domain_end_token = tokenizer.convert_tokens_to_ids(DEFAULT_DOMAIN_END_TOKEN)
        encoder_config.domain_token = tokenizer.convert_tokens_to_ids(DEFAULT_DOMAIN_TOKEN)
        
        if num_new_tokens > 0:
            input_embeddings = self.get_input_embeddings().weight.data
            output_embeddings = self.get_output_embeddings().weight.data
            
            eos_token_id = tokenizer.eos_token_id
            eos_input_embed = input_embeddings[eos_token_id]
            eos_output_embed = output_embeddings[eos_token_id]
            
            for token_id in [encoder_config.domain_start_token, 
                           encoder_config.domain_token, 
                           encoder_config.domain_end_token]:
                input_embeddings[token_id] = eos_input_embed.clone()
                output_embeddings[token_id] = eos_output_embed.clone()
            
            print(f"✓ Initialized {num_new_tokens} domain tokens with eos_token embedding (avoiding random noise)")
        
        if tune_domain_adapter:
            for p in self.get_input_embeddings().parameters():
                p.requires_grad = False
            for p in self.get_output_embeddings().parameters():
                p.requires_grad = False

AutoConfig.register("MultiDomainLlama", MultiDomainLlamaConfig)
AutoModelForCausalLM.register(MultiDomainLlamaConfig, MultiDomainLlamaForCausalLM)
