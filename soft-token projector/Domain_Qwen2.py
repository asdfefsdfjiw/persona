
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss

from transformers import AutoConfig, AutoModelForCausalLM, \
    Qwen2Config, Qwen2Model, Qwen2ForCausalLM
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

from Domain_Encoder import DomainFeatureEncoder, parse_domain_encoder_args


IGNORE_INDEX = -100
DEFAULT_DOMAIN_TOKEN = "<DOMAIN_FEATURE>"
DEFAULT_DOMAIN_START_TOKEN = "<DOMAIN_start>"
DEFAULT_DOMAIN_END_TOKEN = "<DOMAIN_end>"


class DomainQwen2Config(Qwen2Config):
    model_type = "DomainQwen2"
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.domain_hidden_size = kwargs.get('domain_hidden_size', 512)  
        self.domain_encoder = kwargs.get('domain_encoder', None)
        self.use_domain_proj = kwargs.get('use_domain_proj', False)


class DomainQwen2Model(Qwen2Model):
    config_class = DomainQwen2Config

    def __init__(self, config: Qwen2Config):
        super(DomainQwen2Model, self).__init__(config)
        self.domain_start_id = []
        
        if hasattr(config, "domain_encoder"):
            if config.domain_encoder == "DomainFeatureEncoder":
                args = parse_domain_encoder_args()
                self.domain_encoder = DomainFeatureEncoder(args)
        
        if hasattr(config, "use_domain_proj"):
            self.domain_projector = nn.Linear(config.domain_hidden_size, config.hidden_size)

    def get_domain_encoder(self):
        domain_encoder = getattr(self, 'domain_encoder', None)
        if type(domain_encoder) is list:
            domain_encoder = domain_encoder[0]
        return domain_encoder

    def initialize_domain_modules(self, domain_encoder_name, 
                                  pretrain_domain_projector=None, fsdp=None):
        self.config.domain_encoder = domain_encoder_name
        
        if not hasattr(self, 'domain_encoder'):
            if self.config.domain_encoder == "DomainFeatureEncoder":
                args = parse_domain_encoder_args()
                domain_encoder = DomainFeatureEncoder(args)
        else:
            domain_encoder = self.domain_encoder
        
        if fsdp is not None and len(fsdp) > 0:
            self.domain_encoder = [domain_encoder]
        else:
            self.domain_encoder = domain_encoder
        
        self.config.use_domain_proj = True
        
        if not hasattr(self, 'domain_projector'):
            self.domain_projector = nn.Linear(self.config.domain_hidden_size, 
                                             self.config.hidden_size)
        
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
        domain_features: Optional[torch.FloatTensor] = None,  # [B, 37]
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        
        domain_encoder = self.get_domain_encoder()
        if domain_encoder is not None and domain_features is not None and (input_ids.shape[1] != 1 or self.training):
            
            domain_embeddings = domain_encoder(domain_features)  # [B, 512]
            
            domain_proj = self.domain_projector(domain_embeddings)  # [B, hidden_size]
            domain_proj = domain_proj.unsqueeze(1)  # [B, 1, hidden_size]
            
            new_input_embeds = []
            self.domain_start_id = []
            
            for batch_idx, (cur_input_ids, cur_input_embeds) in enumerate(zip(input_ids, inputs_embeds)):
                
                domain_start_tokens = torch.where(cur_input_ids == domain_encoder.config.domain_start_token)[0]
                
                if len(domain_start_tokens) > 0:
                    domain_start_pos = domain_start_tokens[0]
                    self.domain_start_id.append(domain_start_pos)
                    
                    if cur_input_ids[domain_start_pos + 2] != domain_encoder.config.domain_end_token:
            
                        # raise ValueError("DOMAIN_end token should follow DOMAIN_start token")
                        cur_new_input_embeds = cur_input_embeds
                    else:
                  
                        cur_new_input_embeds = torch.cat([
                            cur_input_embeds[:domain_start_pos + 1],  
                            domain_proj[batch_idx],                    
                            cur_input_embeds[domain_start_pos + 2:]    
                        ], dim=0)
                else:
                    cur_new_input_embeds = cur_input_embeds
                    
                new_input_embeds.append(cur_new_input_embeds)
            
            inputs_embeds = torch.stack(new_input_embeds, dim=0)
        
        return super(DomainQwen2Model, self).forward(
            input_ids=None,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict
        )


class DomainQwen2ForCausalLM(Qwen2ForCausalLM):
    config_class = DomainQwen2Config

    def __init__(self, config):
        super(Qwen2ForCausalLM, self).__init__(config)
        self.model = DomainQwen2Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_model(self):
        return self.model

    def get_domain_encoder(self):
        return self.get_model().get_domain_encoder()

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
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict


        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            domain_features=domain_features,
            return_dict=return_dict,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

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

    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs
    ):
        if past_key_values:
            input_ids = input_ids[:, -1:]

        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids}

        model_inputs.update({
            "past_key_values": past_key_values,
            "use_cache": kwargs.get("use_cache"),
            "attention_mask": attention_mask,
            "domain_features": kwargs.get("domain_features", None),
        })
        return model_inputs

    def initialize_domain_tokenizer(self, use_domain_start_end, tokenizer, device,
                                   tune_domain_adapter=False, pretrain_domain_projector=None):
        encoder_config = self.get_domain_encoder().config
        encoder_config.use_domain_start_end = use_domain_start_end

        tokenizer.add_tokens([DEFAULT_DOMAIN_TOKEN], special_tokens=True)
        self.resize_token_embeddings(len(tokenizer))

        if use_domain_start_end:
            num_new_tokens = tokenizer.add_tokens(
                [DEFAULT_DOMAIN_START_TOKEN, DEFAULT_DOMAIN_END_TOKEN], 
                special_tokens=True
            )
            self.resize_token_embeddings(len(tokenizer))
            
            encoder_config.domain_start_token, encoder_config.domain_end_token = \
                tokenizer.convert_tokens_to_ids([DEFAULT_DOMAIN_START_TOKEN, DEFAULT_DOMAIN_END_TOKEN])

            if num_new_tokens > 0:
                input_embeddings = self.get_input_embeddings().weight.data
                output_embeddings = self.get_output_embeddings().weight.data

                input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
                output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)

                input_embeddings[-num_new_tokens:] = input_embeddings_avg
                output_embeddings[-num_new_tokens:] = output_embeddings_avg

            if tune_domain_adapter:
                self.get_model().orig_embeds_params = [
                    self.get_input_embeddings().weight.data.clone().to(device=device)
                ]
                for p in self.get_input_embeddings().parameters():
                    p.requires_grad = False
                for p in self.get_output_embeddings().parameters():
                    p.requires_grad = False

        encoder_config.domain_token = tokenizer.convert_tokens_to_ids([DEFAULT_DOMAIN_TOKEN])[0]


AutoConfig.register("DomainQwen2", DomainQwen2Config)
AutoModelForCausalLM.register(DomainQwen2Config, DomainQwen2ForCausalLM)
