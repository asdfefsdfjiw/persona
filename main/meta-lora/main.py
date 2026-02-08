
import torch
import torch.optim as optim
from transformers import AutoTokenizer, AutoModelForCausalLM
import os
import time
import json
import datetime

from Config import Config
from LLMTaskLoader import LLMTaskLoader
from SoftTokenManager import SoftTokenManager
from MetaTrainer import MetaLoRATrainer

class TrainingLogger:
    def __init__(self, log_path):
        self.log_path = log_path
        # Create/Clear file
        with open(self.log_path, 'w', encoding='utf-8') as f:
            f.write(f"=== Meta-LoRA Training Log ===\n")
            f.write(f"Date: {datetime.datetime.now()}\n\n")
            
    def log(self, message):
        """Append simple message to log"""
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(message + "\n")
            
    def log_task_detail(self, epoch, step, loss, metadata):
        """Log detailed task info (first 20 tasks or intervals)"""
        if metadata is None: return
        
        msg = []
        msg.append(f"--- [Epoch {epoch} | Step {step}] ---")
        msg.append(f"Domain: {metadata.get('domain')}")
        msg.append(f"User ID: {metadata.get('user_id')}")
        msg.append(f"Loss: {loss:.4f}")
        
        # Prompt Info
        msg.append(f"Prompt Config: {json.dumps(metadata.get('components_used'))}")
        msg.append(f"System Prompt Snapshot:\n{metadata.get('system_prompt_snapshot')}")
        
        # Soft Token Info
        st_info = metadata.get('soft_token_info', {})
        msg.append(f"Soft Token Strategy: {st_info.get('strategy')}")
        neighbors = st_info.get('neighbors', [])
        if neighbors:
            msg.append("Neighbors Used for Attention:")
            for n in neighbors:
                msg.append(f"  - {n['name']} (Sim: {n['similarity']:.4f})")
        else:
            msg.append("Neighbors: None (Self or Fallback)")
            
        msg.append("--------------------------------------------------\n")
        
        self.log("\n".join(msg))

def main():

    cfg = Config()
    if not os.path.exists(cfg.output_dir):
        os.makedirs(cfg.output_dir)
    
    # Init Logger
    logger = TrainingLogger(cfg.training_log_path)

    import transformers
    import peft
    import platform
    env_info = (
        f"Environment Info:\n"
        f"  Python: {platform.python_version()}\n"
        f"  PyTorch: {torch.__version__}\n"
        f"  Transformers: {transformers.__version__}\n"
        f"  PEFT: {peft.__version__}\n"
        f"  CUDA: {torch.version.cuda if torch.cuda.is_available() else 'N/A'}\n"
        f"  Device: {cfg.device}\n"
    )
    print(env_info)
    logger.log(env_info)

    pac_config = (
        f"\nPAC-Bayes Regularization Configuration:\n"
        f"  Enabled: {cfg.use_pac_bayes}\n"
        f"  Lambda (Penalty Strength): {cfg.pac_lambda}\n"
        f"  Adaptive Weighting: {cfg.pac_adaptive}\n"
        f"  Expected Effect: {'Smoother loss curve, better generalization' if cfg.use_pac_bayes else 'Baseline training'}\n"
    )
    print(pac_config)
    logger.log(pac_config)
    
    logger.log(f"Config: GlobalPref={cfg.use_global_pref}, TransferredPref={cfg.use_transferred_pref}, SoftToken={cfg.use_domain_soft_token}")
        
    print(f"Initializing Meta-LoRA Experiment on {cfg.device}...")


    print(f"Loading Base Model: {cfg.base_model_path}")
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model_path)
    tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model_path,
        torch_dtype=dtype,
        device_map=cfg.device
    )
    

    base_model.gradient_checkpointing_enable()
    base_model.enable_input_require_grads()
    print("✓ Gradient Checkpointing enabled.")
    

    token_manager = SoftTokenManager(cfg, llama_embed_dim=base_model.config.hidden_size)
    task_loader = LLMTaskLoader(cfg, tokenizer)
    

    trainer = MetaLoRATrainer(base_model, token_manager, cfg)

    optimizer = optim.AdamW(trainer.model.parameters(), lr=cfg.outer_lr)

    print("Start Training...")
    trainer.model.train()
    
    global_step_counter = 0

    loss_history = {
        "step": [],
        "epoch": [],
        "domain": [],
        "total_loss": [],
        "query_loss": [],  # Will be populated if PAC-Bayes is on
        "reg_loss": []     # Will be populated if PAC-Bayes is on
    }
    
    for epoch in range(cfg.num_epochs):
        epoch_loss = 0.0
        valid_steps = 0  
        start_time = time.time()
        
        for step in range(cfg.steps_per_epoch):
            global_step_counter += 1
            optimizer.zero_grad()
            

            
            step_loss = 0

            task_data = task_loader.get_random_task()
            if not task_data:
                continue
                
            domain_name, support, query, metadata = task_data
            
            # Meta Step Forward
            try:
                loss_dict = trainer.meta_step(domain_name, support, query, metadata, return_details=True)
                
                # Extract total loss
                if isinstance(loss_dict, dict):
                    loss = loss_dict['total_loss']
                    query_loss_val = loss_dict.get('query_loss', 0.0)
                    reg_loss_val = loss_dict.get('reg_loss', 0.0)
                else:
                    # Backward compatibility
                    loss = loss_dict
                    query_loss_val = loss.item()
                    reg_loss_val = 0.0

                if torch.isnan(loss) or torch.isinf(loss):
                    print(f"!!! [WARNING] NaN/Inf Loss detected at Epoch {epoch+1} Step {step+1} Domain {domain_name}. Skipping update.")
                    logger.log(f"!!! [WARNING] NaN detected at Epoch {epoch+1} Step {step+1}. SKIPPED.")
                    del loss 
                    continue

                loss.backward()
                
                # Clip Grads
                torch.nn.utils.clip_grad_norm_(trainer.model.parameters(), 1.0)
                
                optimizer.step()
                
                current_loss = loss.item()
                epoch_loss += current_loss
                valid_steps += 1 
                

                loss_history["step"].append(global_step_counter)
                loss_history["epoch"].append(epoch + 1)
                loss_history["domain"].append(domain_name)
                loss_history["total_loss"].append(current_loss)
                loss_history["query_loss"].append(query_loss_val)
                loss_history["reg_loss"].append(reg_loss_val)
                
                # Console Log
                if (step + 1) % 10 == 0:
                    if cfg.use_pac_bayes:
                        pac_info = f" | Q_Loss: {query_loss_val:.4f} | Reg_Loss: {reg_loss_val:.2e}"
                    else:
                        pac_info = ""
                    print(f"Epoch {epoch+1} | Step {step+1} | Domain: {domain_name} | Total_Loss: {current_loss:.4f}{pac_info}")
                    
                # Detailed Info File Log
                if global_step_counter <= 20:
                    logger.log_task_detail(epoch+1, step+1, current_loss, metadata)
                elif (step + 1) % 50 == 0:
                    pac_log = f" (Query={query_loss_val:.4f}, Reg={reg_loss_val:.4f})" if cfg.use_pac_bayes else ""
                    logger.log(f"Epoch {epoch+1} Step {step+1}: Loss={current_loss:.4f}{pac_log} Domain={domain_name}")
                     
            except Exception as e:
                print(f"Error in training step: {e}")
                torch.cuda.empty_cache()
                continue

        avg_loss = epoch_loss / valid_steps if valid_steps > 0 else 0.0
        epoch_msg = f"=== Epoch {epoch+1} Finished | Avg Loss: {avg_loss:.4f} | Valid Steps: {valid_steps}/{cfg.steps_per_epoch} | Time: {(time.time()-start_time)/60:.1f} min ==="
        print(epoch_msg)
        logger.log(epoch_msg)
        
        # Save Checkpoint
        save_path = os.path.join(cfg.output_dir, f"epoch_{epoch+1}")
        trainer.model.save_pretrained(save_path)

        try:
            config_path = os.path.join(save_path, "adapter_config.json")
            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    conf = json.load(f)
                
                # List of known problematic keys from custom PEFT versions
                bad_keys = ['alora_invocation_tokens', 'arrow_config']
                changed = False
                for k in bad_keys:
                    if k in conf:
                        del conf[k]
                        changed = True
                
                if changed:
                    with open(config_path, 'w') as f:
                        json.dump(conf, f, indent=2)
                    print(f"Sanitized adapter_config.json in {save_path}")
        except Exception as e:
            print(f"Warning: Failed to sanitize config: {e}")

        print(f"Saved LoRA weights to {save_path}")

    import pandas as pd
    loss_df = pd.DataFrame(loss_history)
    loss_csv_path = os.path.join(cfg.output_dir, "training_loss_history.csv")
    loss_df.to_csv(loss_csv_path, index=False)
    print(f"\n✓ Loss history saved to {loss_csv_path}")
    print(f"Total steps recorded: {len(loss_history['step'])}")
    print(f"PAC-Bayes enabled: {cfg.use_pac_bayes}")
    

    if cfg.use_pac_bayes:
        reg_losses = [r for r in loss_history['reg_loss'] if r > 0]
        if reg_losses:
            print(f"\nPAC-Bayes Regularization Statistics:")
            print(f"  Non-zero reg_loss count: {len(reg_losses)}/{len(loss_history['reg_loss'])}")
            print(f"  Avg reg_loss: {sum(reg_losses)/len(reg_losses):.6f}")
            print(f"  Max reg_loss: {max(reg_losses):.6f}")
            print(f"  Min reg_loss: {min(reg_losses):.6f}")
            
            logger.log(f"\n=== PAC-Bayes Statistics ===")
            logger.log(f"Non-zero reg_loss: {len(reg_losses)}/{len(loss_history['reg_loss'])}")
            logger.log(f"Avg: {sum(reg_losses)/len(reg_losses):.6f}, Max: {max(reg_losses):.6f}")
        else:
            warning_msg = "WARNING: PAC-Bayes was enabled but reg_loss is always 0! Check configuration."
            print(f"\n⚠️ {warning_msg}")
            logger.log(f"\n⚠️ {warning_msg}")

if __name__ == "__main__":
    main()
