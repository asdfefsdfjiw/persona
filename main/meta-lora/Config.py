
import torch
import os

try:
    import torch_npu
    from torch_npu.contrib import transfer_to_npu
except ImportError:
    pass

class Config:
    def __init__(self):

        self.base_model_path = "/home/ma-user/work/llama3-8b-instruct" 
        self.data_dir = "/home/ma-user/work/data/25domain"                      
        self.output_dir = "/home/ma-user/work/meta-lora/output_meta_lora/new_embedding_k_6"               # 输出目录
        

        self.global_pref_path = "/home/ma-user/work/Global_Preference/global_preferences(1).jsonl"

        self.transferred_pref_dir = "/home/ma-user/work/similar_user_preference" 
        self.domain_emb_path = "/home/ma-user/work/Soft-token/domain_embeddings_paper_kw.pt"        # GNN 输出
        self.adapter_model_path = "/home/ma-user/work/Soft-token/checkpoints/multidomain_adapter_stage1_llama_v3"    # Adapter 权重目录
        self.training_log_path = os.path.join(self.output_dir, "training_log.txt") 
        self.use_global_pref = True       
        self.use_transferred_pref = True  
        self.use_domain_soft_token = True 

        self.use_domain_attention = True  
  
        self.domain_top_k = 6         
        self.domain_threshold = 0.55 
        self.use_collab_soft_token = False 
        self.domain_feature_dim = 256  # Input GNN Dim
        self.domain_hidden_size = 256  # Hidden Dim (was 512 in default, but 256 in Stage 1 script)
        self.domain_output_dim = 256   
        self.domain_dropout = 0.1
        self.domain_num_heads = 4

        self.seed = 42
        if torch.cuda.is_available():
            self.device = "cuda"
        elif hasattr(torch, 'npu') and torch.npu.is_available():
            self.device = "npu"
            print("Running on Huawei NPU (Ascend)!")
        else:
            self.device = "cpu"
    
        self.num_epochs = 20
      
        self.steps_per_epoch = 1000 
    
        self.meta_batch_size = 1 
        
        self.k_shot = 8   
        self.q_query = 2    

        self.inner_lr = 1e-3  
        self.outer_lr = 1e-4  
        self.inner_steps = 2  
       
        self.lora_r = 16
        self.lora_alpha = 32
        self.lora_dropout = 0.05
        # Llama 3 module names
        self.lora_target_modules = ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

        self.use_pac_bayes = True         

        self.pac_lambda = 500            
        self.pac_adaptive = True         

        self.max_seq_len = 768 