import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
import math

class RewardManager:
    def __init__(self, downstream_llm, domain_classifier, device='cuda'):
        self.downstream_llm = downstream_llm
        self.domain_classifier = domain_classifier
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)
        self.device = device

    def compute_utility_reward(self, query, summary, y_pos, y_neg, beta=1.0):
        # 1. Margin with z
        # We must ensure DownstreamLLM (which is now just the Policy Model) uses disable_adapter() context outside
        # But wait, RewardManager is called inside the training loop.
        # The passing of the context manager is tricky here.
        # Ideally, RewardManager just calls .get_log_prob, and the CALLER (train.py) handles the adapter state.
        
        log_p_pos_z = self.downstream_llm.get_log_prob(query, summary, y_pos)
        log_p_neg_z = self.downstream_llm.get_log_prob(query, summary, y_neg)
        margin_z = log_p_pos_z - log_p_neg_z

        # 2. Baseline
        log_p_pos_base = self.downstream_llm.get_log_prob(query, "", y_pos)
        log_p_neg_base = self.downstream_llm.get_log_prob(query, "", y_neg)
        margin_base = log_p_pos_base - log_p_neg_base

        delta = margin_z - margin_base
        return torch.sigmoid(torch.tensor(beta * delta)).item()

    def compute_domain_reward(self, summary, num_domains):
        if self.domain_classifier is None:
            return 0.0
            
        entropy = self.domain_classifier.get_entropy([summary])
        max_entropy = torch.log(torch.tensor(float(num_domains))).to(self.device)
        return (entropy / max_entropy).item()

    def compute_stability_reward(self, summary_a, summary_b, history_a, history_b, kappa=5.0, tau=0.5):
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

    def compute_total_reward(self, query, summary_a, summary_b, 
                             history_a, history_b,
                             y_pos, y_neg, 
                             num_domains, weights):
        
        r_util = self.compute_utility_reward(query, summary_a, y_pos, y_neg)
        r_dom = self.compute_domain_reward(summary_a, num_domains)
        r_stab = self.compute_stability_reward(summary_a, summary_b, history_a, history_b)
        r_len = self.compute_length_penalty(summary_a)
        r_fmt = self.compute_format_reward(summary_a)
        
        w_fmt = weights.get('fmt', 0.5)
        
        total = (weights['util'] * r_util + 
                 weights['dom'] * r_dom + 
                 weights['stab'] * r_stab +
                 w_fmt * r_fmt - 
                 weights['len'] * r_len)
                 
        return total, {'r_util': r_util, 'r_dom': r_dom, 'r_stab': r_stab, 'r_len': r_len, 'r_fmt': r_fmt}
