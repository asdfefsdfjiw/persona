import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
import math
from collections import defaultdict

class RewardManager:
    def __init__(self, downstream_llm, domain_classifier, device='cuda'):
        self.downstream_llm = downstream_llm
        self.domain_classifier = domain_classifier
        self.embedding_model = SentenceTransformer('/home/ma-user/work/all-MiniLM-L6-v2', device=device)
        self.device = device

    def compute_utility_reward(self, query, summary, y_pos, y_neg, beta=1.0):
         
        log_p_pos_z = self.downstream_llm.get_log_prob(query, summary, y_pos)
        log_p_neg_z = self.downstream_llm.get_log_prob(query, summary, y_neg)
        margin_z = log_p_pos_z - log_p_neg_z

        
        log_p_pos_base = self.downstream_llm.get_log_prob(query, "", y_pos)
        log_p_neg_base = self.downstream_llm.get_log_prob(query, "", y_neg)
        margin_base = log_p_pos_base - log_p_neg_base

        delta = margin_z - margin_base
        return torch.sigmoid(torch.tensor(beta * delta)).item()

    def compute_utility_reward_batch(self, query, summaries, y_pos, y_neg, margin_base, beta=1.0):
        """
        Batched utility computation.
        summaries: List[str] of length K
        """
        # Batch construction:
        # [S1+Pos, S1+Neg, S2+Pos, S2+Neg, ...]
        queries_exp = []
        sums_exp = []
        resps_exp = []
        
        for s in summaries:
            queries_exp.extend([query, query])
            sums_exp.extend([s, s])
            resps_exp.extend([y_pos, y_neg])
            
        # Run Batch Inference
        log_probs = self.downstream_llm.get_batch_log_probs(queries_exp, sums_exp, resps_exp)
        
        rewards = []
        for i in range(len(summaries)):
            # log_probs indices: 2*i for pos, 2*i+1 for neg
            lp_pos = log_probs[2*i]
            lp_neg = log_probs[2*i+1]
            margin_z = lp_pos - lp_neg
            
            delta = margin_z - margin_base
            rewards.append(torch.sigmoid(torch.tensor(beta * delta)).item())
            
        return rewards

    def compute_domain_reward(self, summary_list, num_domains):
        # We can also batch domain reward if summary_list is provided
        if self.domain_classifier is None:
            return [0.0] * len(summary_list)
        
        # summary_list is List[str]
        entropy = self.domain_classifier.get_entropy(summary_list) # Returns tensor [K]
        max_entropy = torch.log(torch.tensor(float(num_domains))).to(self.device)
        return (entropy / max_entropy).tolist()

    def compute_stability_reward(self, summary_a, summary_b, history_a, history_b, kappa=5.0, tau=0.5):
        # ... logic unchanged for single instance, batching requires changing embedding model ...
        # For now keep loop or assume fast enough (embedding is light)
        with torch.no_grad():
            emb_hist_a = self.embedding_model.encode(history_a, convert_to_tensor=True)
            emb_hist_b = self.embedding_model.encode(history_b, convert_to_tensor=True)
            s = F.cosine_similarity(emb_hist_a.unsqueeze(0), emb_hist_b.unsqueeze(0)).item()
            
            gate = torch.sigmoid(torch.tensor(kappa * (s - tau))).item()
            
            emb_z_a = self.embedding_model.encode(summary_a, convert_to_tensor=True)
            emb_z_b = self.embedding_model.encode(summary_b, convert_to_tensor=True)
            cosine_sim = F.cosine_similarity(emb_z_a.unsqueeze(0), emb_z_b.unsqueeze(0)).item()
        
        return gate * cosine_sim

    def compute_length_penalty(self, summary, target_length=250):
        length = len(summary.split())
        # Soft penalty: No penalty if under target + 50 buffer
        # Then linear
        limit = target_length + 50
        if length <= limit:
            return 0.0
        return (length - limit) * 0.05 # Smaller slope

    def compute_format_reward(self, summary):
        score = 0.0
        if "GP_CORE:" in summary: score += 0.4
        if "GP_FLEX:" in summary: score += 0.4
        
        count = 0
        for i in range(1, 9):
            if f"{i}." in summary or chr(9311 + i) in summary: 
                count += 1
        score += min(0.2, count * 0.025)
        return score

    def compute_total_reward_batched(self, query, summaries_a, summary_b, 
                             history_a, history_b,
                             y_pos, y_neg, 
                             num_domains, weights):
        
        # 1. Precompute Baseline (Constant for this query)
        
        lp_base = self.downstream_llm.get_batch_log_probs([query, query], ["", ""], [y_pos, y_neg])
        margin_base = lp_base[0] - lp_base[1]
        
        # 2. Batched Utility
        r_util_list = self.compute_utility_reward_batch(query, summaries_a, y_pos, y_neg, margin_base)
        
        # 3. Batched Domain
        r_dom_list = self.compute_domain_reward(summaries_a, num_domains)
        
        # 4. Loop only for Stability/Format (Cpu bound or light)
        final_rewards = []
        metrics_sum = defaultdict(float)
        
        for k, z_k in enumerate(summaries_a):
            r_util = r_util_list[k]
            r_dom = r_dom_list[k]
            r_stab = self.compute_stability_reward(z_k, summary_b, history_a, history_b)
            r_len = self.compute_length_penalty(z_k)
            r_fmt = self.compute_format_reward(z_k)
            
            w_fmt = weights.get('fmt', 0.5)
        
            total = (weights['util'] * r_util + 
                     weights['dom'] * r_dom + 
                     weights['stab'] * r_stab +
                     w_fmt * r_fmt - 
                     weights['len'] * r_len)
            
            final_rewards.append(total)
            metrics_sum['r_util'] += r_util
            metrics_sum['r_dom'] += r_dom
            metrics_sum['r_stab'] += r_stab
            metrics_sum['r_fmt'] += r_fmt
            
        return final_rewards, metrics_sum
