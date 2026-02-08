"""
Visualization Script for Ablation Study Results
Generates publication-quality plots for the paper
"""
import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import argparse

# Set publication style
plt.style.use('seaborn-v0_8-paper')
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 10
plt.rcParams['figure.figsize'] = (6, 4)

def plot_loss_vs_tokens(summary_file, output_dir):
    """Plot final loss vs number of tokens"""
    with open(summary_file, 'r') as f:
        data = json.load(f)
    
    results = sorted(data['results'], key=lambda x: x['num_soft_tokens'])
    
    tokens = [r['num_soft_tokens'] for r in results]
    losses = [r.get('final_loss', np.nan) for r in results]
    
    # Remove NaN values
    valid_idx = [i for i, loss in enumerate(losses) if not np.isnan(loss)]
    tokens = [tokens[i] for i in valid_idx]
    losses = [losses[i] for i in valid_idx]
    
    fig, ax = plt.subplots()
    ax.plot(tokens, losses, 'o-', linewidth=2, markersize=8, color='#2E86AB')
    ax.set_xlabel('Number of Soft Tokens', fontsize=12)
    ax.set_ylabel('Final Training Loss', fontsize=12)
    ax.set_title('Ablation Study: Soft-Token Count vs Performance', fontsize=13, pad=10)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xticks(tokens)
    
    # Highlight best configuration
    best_idx = np.argmin(losses)
    ax.scatter([tokens[best_idx]], [losses[best_idx]], 
               s=200, c='red', marker='*', zorder=5,
               label=f'Best: N={tokens[best_idx]}')
    ax.legend()
    
    plt.tight_layout()
    output_path = Path(output_dir) / 'loss_vs_tokens.pdf'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved plot: {output_path}")
    plt.close()

def plot_params_vs_performance(summary_file, output_dir):
    """Plot parameter count vs performance trade-off"""
    with open(summary_file, 'r') as f:
        data = json.load(f)
    
    results = sorted(data['results'], key=lambda x: x['num_soft_tokens'])
    
    tokens = []
    losses = []
    params = []
    
    for r in results:
        if r.get('final_loss') and r.get('trainable_parameters'):
            tokens.append(r['num_soft_tokens'])
            losses.append(r['final_loss'])
            params.append(r['trainable_parameters'] / 1e6)  # in millions
    
    fig, ax1 = plt.subplots()
    
    color1 = '#A23E48'
    ax1.set_xlabel('Number of Soft Tokens', fontsize=12)
    ax1.set_ylabel('Final Loss', color=color1, fontsize=12)
    ax1.plot(tokens, losses, 'o-', color=color1, linewidth=2, markersize=8, label='Loss')
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.grid(True, alpha=0.3, linestyle='--')
    
    ax2 = ax1.twinx()
    color2 = '#6A994E'
    ax2.set_ylabel('Trainable Params (M)', color=color2, fontsize=12)
    ax2.plot(tokens, params, 's--', color=color2, linewidth=2, markersize=8, label='Params')
    ax2.tick_params(axis='y', labelcolor=color2)
    
    ax1.set_xticks(tokens)
    plt.title('Performance vs Efficiency Trade-off', fontsize=13, pad=10)
    
    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    
    plt.tight_layout()
    output_path = Path(output_dir) / 'tradeoff_plot.pdf'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved plot: {output_path}")
    plt.close()

def plot_relative_improvement(summary_file, output_dir):
    """Plot relative improvement over baseline"""
    with open(summary_file, 'r') as f:
        data = json.load(f)
    
    results = sorted(data['results'], key=lambda x: x['num_soft_tokens'])
    
    tokens = [r['num_soft_tokens'] for r in results if r.get('final_loss')]
    losses = [r['final_loss'] for r in results if r.get('final_loss')]
    
    # Calculate relative improvement
    baseline = losses[0]
    improvements = [(baseline - loss) / baseline * 100 for loss in losses]
    
    fig, ax = plt.subplots()
    colors = ['#E63946' if imp < 0 else '#06D6A0' for imp in improvements]
    bars = ax.bar(range(len(tokens)), improvements, color=colors, alpha=0.8, edgecolor='black')
    
    ax.set_xlabel('Number of Soft Tokens', fontsize=12)
    ax.set_ylabel('Relative Improvement (%)', fontsize=12)
    ax.set_title('Performance Gain Relative to Single Token', fontsize=13, pad=10)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax.set_xticks(range(len(tokens)))
    ax.set_xticklabels(tokens)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, improvements)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:+.1f}%',
                ha='center', va='bottom' if val > 0 else 'top', 
                fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    output_path = Path(output_dir) / 'relative_improvement.pdf'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved plot: {output_path}")
    plt.close()

def generate_all_plots(summary_file, output_dir):
    """Generate all visualization plots"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Generating publication plots...")
    
    try:
        plot_loss_vs_tokens(summary_file, output_dir)
    except Exception as e:
        print(f"Error in loss plot: {e}")
    
    try:
        plot_params_vs_performance(summary_file, output_dir)
    except Exception as e:
        print(f"Error in trade-off plot: {e}")
    
    try:
        plot_relative_improvement(summary_file, output_dir)
    except Exception as e:
        print(f"Error in improvement plot: {e}")
    
    print(f"\n✓ All plots saved to: {output_dir}")
    print("\nGenerated files:")
    print("  - loss_vs_tokens.pdf")
    print("  - tradeoff_plot.pdf")
    print("  - relative_improvement.pdf")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize ablation study results")
    parser.add_argument("--summary_file", type=str, required=True,
                        help="Path to summary.json")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory for plots (default: same as summary_file)")
    args = parser.parse_args()
    
    if args.output_dir is None:
        args.output_dir = Path(args.summary_file).parent / "plots"
    
    generate_all_plots(args.summary_file, args.output_dir)
