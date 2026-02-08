import numpy as np
import pickle
from sklearn.metrics.pairwise import cosine_similarity

def test_similarity_weights(features_path, target_domain, num_domains=3, threshold=0.6):

    with open(features_path, 'rb') as f:
        features = pickle.load(f)
    
    domain_names = list(features.keys())
    feature_matrix = np.array([features[d] for d in domain_names])
    sim_matrix = cosine_similarity(feature_matrix)
    
    name2idx = {name: i for i, name in enumerate(domain_names)}


    
    idx = name2idx[target_domain]
    sim_scores = sim_matrix[idx]
    

    neighbor_indices = [idx]
    neighbor_similarities = [1.0]

    other_indices = [i for i in range(len(sim_scores)) if i != idx]
    other_sims = sim_scores[other_indices]
    sorted_order = np.argsort(other_sims)[::-1]
    
    
    rank = 1
    for i in sorted_order:
        actual_idx = other_indices[i]
        similarity = sim_scores[actual_idx]
        domain_name = domain_names[actual_idx]
        
        status = ""
        if len(neighbor_indices) < num_domains and similarity >= threshold:
            neighbor_indices.append(actual_idx)
            neighbor_similarities.append(similarity)
            status = "chosen"
        elif similarity < threshold:
            status = f"less than ({threshold})"
        else:
            status = "pass"
        
        print(f"  {rank:<4} {domain_name:<20} {similarity:<10.4f} {status}")
        rank += 1

    original_count = len(neighbor_indices)
    while len(neighbor_indices) < num_domains:
        neighbor_indices.append(idx)
        neighbor_similarities.append(1.0)

    neighbor_weights = np.array(neighbor_similarities, dtype=np.float32)
    exp_weights = np.exp(neighbor_weights * 2)
    neighbor_weights = exp_weights / exp_weights.sum()
    

    
    for i, (idx_val, sim, weight) in enumerate(zip(neighbor_indices, neighbor_similarities, neighbor_weights)):
        domain_name = domain_names[idx_val]
        marker = "★" if idx_val == idx else " "
        print(f"{marker} {i+1:<4} {domain_name:<20} {sim:<10.4f} {weight:<15.6f} {weight*100:.2f}%")
    
    if original_count < num_domains:
        print(f"\n warning: only {original_count-1} domain")
    



if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 3:
        print("python test_similarity_weights.py <features_path> <target_domain> [num_domains] [threshold]")
        print("python test_similarity_weights.py training_data/domain_features.pkl food_delivery 3 0.6")
        sys.exit(1)
    
    features_path = sys.argv[1]
    target_domain = sys.argv[2]
    num_domains = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    threshold = float(sys.argv[4]) if len(sys.argv) > 4 else 0.6
    
    test_similarity_weights(features_path, target_domain, num_domains, threshold)
