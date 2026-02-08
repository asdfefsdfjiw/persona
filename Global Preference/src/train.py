import torch
try:
    import torch_npu
    from torch_npu.contrib import transfer_to_npu
except ImportError:
    pass
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
from tqdm import tqdm
import os
import torch.nn.functional as F
import random
import time
import json
import matplotlib.pyplot as plt

# Import from our updated files
from models import GlobalPreferenceExtractor, DomainClassifier, DownstreamLLM
from rewards import RewardManager
from data import MultiDomainUserDataset, collate_fn

def get_device():
    if hasattr(torch, 'npu') and torch.npu.is_available():
        return torch.device("npu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_phase_weights(epoch, total_epochs):
    phase_len = total_epochs / 3
    if epoch < phase_len:
        return {'util': 1.0, 'dom': 0.0, 'stab': 0.0, 'len': 0.1, 'fmt': 0.5}
    elif epoch < 2 * phase_len:
        return {'util': 1.0, 'dom': 0.5, 'stab': 0.0, 'len': 0.1, 'fmt': 0.5}
    else:
        return {'util': 1.0, 'dom': 0.5, 'stab': 0.5, 'len': 0.1, 'fmt': 0.5}

def plot_metrics(history, output_dir):
    """
    Plots loss and rewards from history dict.
    """
    epochs = range(1, len(history['loss']) + 1)
    
    # Plot Loss
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history['loss'], label='Training Loss')
    plt.title('Training Loss per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, 'loss_curve.png'))
    plt.close()

    # Plot Rewards
    plt.figure(figsize=(10, 5))
    for key in ['r_util', 'r_dom', 'r_stab', 'r_fmt']:
        if key in history:
            plt.plot(epochs, history[key], label=key)
    
    plt.title('Average Rewards per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Reward Value')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, 'rewards_curve.png'))
    plt.close()

def train(args):
    device = get_device()
    print(f"Using device: {device}")
    
    # 1. Initialize Models (Single Shared Base)
    # The policy model wraps the base model with LoRA. 
    # The base model and tokenizer are used inside RewardManager via DownstreamLLM.
    print("Initializing models (LoRA Enabled)...")
    policy_model = GlobalPreferenceExtractor(args.base_model, device=device, use_lora=True)
    
    if args.domain_clf_path:
        domain_classifier = DomainClassifier(num_domains=args.num_domains, device=device, load_path=args.domain_clf_path)
        domain_classifier.eval()
    else:
        print("Warning: No domain classifier path provided.")
        domain_classifier = None
    
    # downstream_llm shares the same base model (without LoRA adapter active usually)
    # The RewardManager.compute_utility_reward needs context management for disable_adapter if accessing model directly
    # DownstreamLLM takes the raw model.
    downstream_llm = DownstreamLLM(policy_model.model, policy_model.tokenizer, device=device)
    
    reward_manager = RewardManager(downstream_llm, domain_classifier, device=device)
    
    optimizer = optim.AdamW(policy_model.model.parameters(), lr=args.lr)
    
    # 2. Data Loader (Auto-scans directory)
    print(f"Loading Dataset from {args.data_path}...")
    dataset = MultiDomainUserDataset(args.data_path, mode='train', target_domain=args.target_domain)
    
    if len(dataset) == 0:
        print("Error: Empty dataset. Check 25domain folder path.")
        return

    # Windows NPU issue handling: num_workers=0 safe
    # Filter dataset for debugging speed if needed or shuffle
    if len(dataset) > 5000:
        print(f"Large dataset detected ({len(dataset)}). Subsampling 1000 per epoch for efficiency.")
        # But we need to keep randomness. We will handle subsampling in the loop or use RandomSampler with replacement?
        # Better: use Subset
        indices = torch.randperm(len(dataset))[:1000].tolist()
        from torch.utils.data import Subset
        train_subset = Subset(dataset, indices)
        dataloader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    else:
        dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    
    target_info = args.target_domain if args.target_domain else "Dynamic LODO"
    print(f"Starting GRPO training (Target: {target_info})...")
    
    # Metric History
    history = {
        "loss": [],
        "r_util": [],
        "r_dom": [],
        "r_stab": [],
        "r_fmt": []
    }
    
    start_time = time.time()
    
    for epoch in range(args.epochs):
        # Refresh subsample every epoch if needed (requires recreating dataloader)
        if len(dataset) > 5000:
             indices = torch.randperm(len(dataset))[:1000].tolist()
             train_subset = Subset(dataset, indices)
             dataloader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
             
        weights = get_phase_weights(epoch, args.epochs)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\nExample {epoch+1}/{args.epochs} | Weights: {weights} | LR: {current_lr}")
        
        total_loss = 0
        epoch_rewards = {"r_util": 0, "r_dom": 0, "r_stab": 0, "r_fmt": 0}
        num_batches = len(dataloader)
        
        # Progress Bar
        pbar = tqdm(enumerate(dataloader), total=num_batches, desc=f"Epoch {epoch+1}")
        
        for batch_idx, batch in pbar:
            optimizer.zero_grad()
            
            history_a_list = batch['history_a']
            history_b_list = batch['history_b']
            queries = batch['query']
            y_pos_list = batch['y_pos']
            y_neg_list = batch['y_neg']
            
            # --- Per User Group Processing ---
            batch_loss = 0
            
            for i in range(len(history_a_list)):
                hist_a = history_a_list[i]
                hist_b = history_b_list[i]
                query = queries[i]
                y_pos = y_pos_list[i]
                y_neg = y_neg_list[i]
                
                K = args.num_samples
                
                # Step 1: Generate K candidates (Efficient Batch Generation)
                # Max new tokens reduced to 200 for speed
                summaries_a_list, prompts_list = policy_model.generate_summary(
                    [hist_a], 
                    max_new_tokens=200, 
                    num_return_sequences=K
                )
                prompt_text = prompts_list[0]
                
                # Reference Summary
                with torch.no_grad(), policy_model.model.disable_adapter():
                    summaries_b_list, _ = policy_model.generate_summary([hist_b], max_new_tokens=200, num_return_sequences=1)
                    summary_b = summaries_b_list[0]
                
                # Step 2: Batched Rewards Check
                with torch.no_grad(), policy_model.model.disable_adapter():
                    # New Batched API
                    rewards_list, r_metrics_sum = reward_manager.compute_total_reward_batched(
                        query, summaries_a_list, summary_b, hist_a, hist_b, y_pos, y_neg, args.num_domains, weights
                    )
                    
                    # Accumulate metrics
                    for key in epoch_rewards:
                        if key in r_metrics_sum:
                            epoch_rewards[key] += r_metrics_sum[key] / (K * len(history_a_list) * num_batches)
                            
                    # Compute Reference LogProbs (Base Model)
                    full_inputs = [prompt_text + s for s in summaries_a_list]
                    encodings = policy_model.tokenizer(full_inputs, return_tensors='pt', padding=True, truncation=True).to(device)
                    prompt_len_tokens = policy_model.tokenizer(prompt_text, return_tensors='pt').input_ids.shape[1]
                    start_indices = [prompt_len_tokens] * K
                    
                    ref_log_probs = policy_model.compute_log_probs(encodings.input_ids, encodings.attention_mask, start_indices)
                
                # Step 3: Policy LogProbs (Adapter Enabled)
                policy_log_probs = policy_model.compute_log_probs(encodings.input_ids, encodings.attention_mask, start_indices)
                
                # Step 4: GRPO Loss
                beta_kl = 0.04
                kl_div = policy_log_probs - ref_log_probs
                
                r_final_list = []
                for k in range(K):
                    r_val = rewards_list[k] - beta_kl * kl_div[k].item()
                    r_final_list.append(r_val)
                
                rewards_tensor = torch.tensor(r_final_list).to(device)
                
                # Standardization across K samples
                if K > 1:
                    mean_r = rewards_tensor.mean()
                    std_r = rewards_tensor.std() + 1e-8
                    advantages = (rewards_tensor - mean_r) / std_r
                else:
                    advantages = rewards_tensor
                
                # Policy Gradient Loss
                user_loss = 0
                for k in range(K):
                    user_loss += -advantages[k].detach() * policy_log_probs[k]
                
                batch_loss += user_loss / K # Average over K samples
            
            # Average batch loss over user batch size
            
            # Average batch loss over batch size
            if len(history_a_list) > 0:
                batch_loss = batch_loss / len(history_a_list)
            
            batch_loss.backward()
            optimizer.step()
            total_loss += batch_loss.item()
            
            # Memory Cleanup
            if torch.npu.is_available():
                torch.npu.empty_cache()
            
            # Update Progress Bar
            avg_loss = total_loss / (batch_idx + 1)
            pbar.set_postfix({
                "Loss": f"{avg_loss:.4f}", 
                "Util": f"{epoch_rewards['r_util'] * num_batches / (batch_idx+1):.2f}",
                "Fmt": f"{epoch_rewards['r_fmt'] * num_batches / (batch_idx+1):.2f}"
            })
            
        epoch_avg_loss = total_loss / num_batches
        print(f"Epoch {epoch+1} Completed. Avg Loss: {epoch_avg_loss:.4f}")
        
        # Log History
        history['loss'].append(epoch_avg_loss)
        for key in epoch_rewards:
            history[key].append(epoch_rewards[key])
        
        # Save Checkpoint
        if (epoch + 1) % args.save_interval == 0:
            ckpt_path = os.path.join(args.output_dir, f"checkpoint_{epoch+1}")
            try:
                policy_model.model.save_pretrained(ckpt_path)
                policy_model.tokenizer.save_pretrained(ckpt_path)
                print(f"Saved checkpoint to {ckpt_path}")
            except Exception as e:
                print(f"Error saving checkpoint: {e}")
                
        # Estimate Time
        elapsed = time.time() - start_time
        avg_epoch_time = elapsed / (epoch + 1)
        remaining = avg_epoch_time * (args.epochs - (epoch + 1))
        print(f"Time Elapsed: {elapsed/60:.1f}m | Est. Remaining: {remaining/60:.1f}m")
    
    # Final Plot & Log Save
    print("Training Complete. Generating report...")
    plot_metrics(history, args.output_dir)
    with open(os.path.join(args.output_dir, "training_log.json"), 'w') as f:
        json.dump(history, f, indent=4)
        
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--downstream_model", type=str, default=None) 
    parser.add_argument("--data_path", type=str, required=True, help="Directory containing .jsonl domain files")
    parser.add_argument("--domain_clf_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="./checkpoints")
    parser.add_argument("--target_domain", type=str, default=None)
    parser.add_argument("--num_domains", type=int, default=25)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1, help="Number of users per batch step")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--num_samples", type=int, default=2)
    parser.add_argument("--save_interval", type=int, default=1)
    
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    train(args)
