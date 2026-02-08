import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict
try:
    from sklearn.manifold import TSNE
    import umap
except ImportError:
    TSNE = None
    umap = None
    print("Warning: sklearn or umap-learn not installed. Visualization might fail.")

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Evaluation.config import EvalConfig
from Evaluation.utils import EmbeddingLoader

def visualize_embeddings(method='tsne', output_path='domain_embeddings_viz.png'):

    print(f"Loading embeddings from {EvalConfig.DOMAIN_EMBEDDING_PATH}...")
    embeddings = EmbeddingLoader.load_domain_embeddings()
    
    if isinstance(embeddings, dict):
        labels = list(embeddings.keys())
        vectors = torch.stack([embeddings[k] for k in labels]).numpy()
    elif isinstance(embeddings, torch.Tensor):
        vectors = embeddings.numpy()
        all_domains = EvalConfig.SOURCE_DOMAINS + EvalConfig.TARGET_DOMAINS + EvalConfig.OTHER_DOMAINS
        if len(vectors) == len(all_domains):
            labels = all_domains
        else:
            labels = [f"Domain_{i}" for i in range(len(vectors))]
            print(f"Warning: Embedding count ({len(vectors)}) matches no domain list. Using generic labels.")
    else:
        raise ValueError("Unknown embedding format")

    print(f"Reducing dimensions with {method}...")
    if method == 'tsne':
        if TSNE is None: raise ImportError("Please install scikit-learn")
        reducer = TSNE(n_components=2, perplexity=min(30, len(labels)-1), random_state=42)
        vectors_2d = reducer.fit_transform(vectors)
    elif method == 'umap':
        if umap is None: raise ImportError("Please install umap-learn")
        reducer = umap.UMAP(random_state=42)
        vectors_2d = reducer.fit_transform(vectors)
    else:
        raise ValueError("Method must be 'tsne' or 'umap'")

    plt.figure(figsize=(12, 10))
    for i, label in enumerate(labels):
        color = 'gray' # Other
        marker = 'o'
        if label in EvalConfig.SOURCE_DOMAINS:
            color = 'blue'
            marker = '^' # Triangle for Source
        elif label in EvalConfig.TARGET_DOMAINS:
            color = 'red'
            marker = '*' # Star for Target
            
        plt.scatter(vectors_2d[i, 0], vectors_2d[i, 1], c=color, marker=marker, s=100, alpha=0.7)
        plt.annotate(label, (vectors_2d[i, 0], vectors_2d[i, 1]), xytext=(5, 2), textcoords='offset points')

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='^', color='w', markerfacecolor='blue', markersize=10, label='Source Domains'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor='red', markersize=15, label='Target Domains'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=10, label='Other Domains')
    ]
    plt.legend(handles=legend_elements, loc='upper right')
    
    plt.title(f"Domain Embeddings Visualization ({method.upper()})")
    plt.grid(True, alpha=0.3)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    print(f"Saved visualization to {output_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="tsne", choices=["tsne", "umap"])
    parser.add_argument("--output", default="results/soft_token/embedding_viz.png")
    args = parser.parse_args()
    
    visualize_embeddings(args.method, args.output)
