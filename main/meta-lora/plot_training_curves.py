import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import argparse
import os

def smooth_curve(values, weight=0.9):
    """
    Exponential Moving Average (EMA)
    """
    smoothed = []
    last = values[0]
    for v in values:
        smoothed_val = last * weight + (1 - weight) * v
        smoothed.append(smoothed_val)
        last = smoothed_val
    return np.array(smoothed)

def compute_variance(values, window=100):

    variances = []
    for i in range(len(values)):
        start = max(0, i - window // 2)
        end = min(len(values), i + window // 2)
        window_data = values[start:end]
        variances.append(np.var(window_data))
    return np.array(variances)

def plot_comparison(baseline_csv, pacbayes_csv, output_dir="plots"):

    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading Baseline: {baseline_csv}")
    df_baseline = pd.read_csv(baseline_csv)
    print(f"Loading PAC-Bayes: {pacbayes_csv}")
    df_pacbayes = pd.read_csv(pacbayes_csv)
    

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('PAC-Bayes Regularization Effect on Training Dynamics', fontsize=16, fontweight='bold')

    ax1 = axes[0, 0]
    
    # Baseline
    steps_b = df_baseline['step'].values
    loss_b = df_baseline['total_loss'].values
    smoothed_b = smooth_curve(loss_b, weight=0.95)
    
    ax1.plot(steps_b, loss_b, alpha=0.3, color='blue', linewidth=0.5, label='Baseline (Raw)')
    ax1.plot(steps_b, smoothed_b, color='blue', linewidth=2, label='Baseline (Smoothed)')
    
    # PAC-Bayes
    steps_p = df_pacbayes['step'].values
    loss_p = df_pacbayes['total_loss'].values
    smoothed_p = smooth_curve(loss_p, weight=0.95)
    
    ax1.plot(steps_p, loss_p, alpha=0.3, color='red', linewidth=0.5, label='PAC-Bayes (Raw)')
    ax1.plot(steps_p, smoothed_p, color='red', linewidth=2, label='PAC-Bayes (Smoothed)')
    
    ax1.set_xlabel('Training Step', fontsize=12)
    ax1.set_ylabel('Total Loss', fontsize=12)
    ax1.set_title('(A) Total Loss Curve', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[0, 1]
    
    var_b = compute_variance(loss_b, window=100)
    var_p = compute_variance(loss_p, window=100)
    
    ax2.plot(steps_b, var_b, color='blue', linewidth=2, label='Baseline Variance', alpha=0.8)
    ax2.plot(steps_p, var_p, color='red', linewidth=2, label='PAC-Bayes Variance', alpha=0.8)
    
    ax2.set_xlabel('Training Step', fontsize=12)
    ax2.set_ylabel('Loss Variance (Window=100)', fontsize=12)
    ax2.set_title('(B) Loss Variance (Smoothness)', fontsize=14, fontweight='bold')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    # Add Stats
    avg_var_b = np.mean(var_b)
    avg_var_p = np.mean(var_p)
    reduction = (avg_var_b - avg_var_p) / avg_var_b * 100 if avg_var_b > 0 else 0
    
    textstr = f'Avg Variance:\nBaseline: {avg_var_b:.4f}\nPAC-Bayes: {avg_var_p:.4f}\nReduction: {reduction:.1f}%'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax2.text(0.05, 0.95, textstr, transform=ax2.transAxes, fontsize=10,
             verticalalignment='top', bbox=props)

    ax3 = axes[1, 0]
    
    if 'query_loss' in df_pacbayes.columns and 'reg_loss' in df_pacbayes.columns:
        query_p = df_pacbayes['query_loss'].values
        reg_p = df_pacbayes['reg_loss'].values
        
        # Smooth
        query_smooth = smooth_curve(query_p, weight=0.95)
        reg_smooth = smooth_curve(reg_p, weight=0.95)
        
        ax3.plot(steps_p, query_smooth, color='green', linewidth=2, label='Query Loss (Smoothed)')
        ax3.plot(steps_p, reg_smooth, color='orange', linewidth=2, label='Regularization Loss (Smoothed)')
        ax3.plot(steps_p, smoothed_p, color='red', linewidth=2, linestyle='--', label='Total Loss (Query + Reg)', alpha=0.7)
        
        ax3.set_xlabel('Training Step', fontsize=12)
        ax3.set_ylabel('Loss Value', fontsize=12)
        ax3.set_title('(C) Loss Decomposition (PAC-Bayes)', fontsize=14, fontweight='bold')
        ax3.legend(loc='upper right')
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'Loss decomposition not available\n(Query/Reg loss not recorded)', 
                 ha='center', va='center', fontsize=12, transform=ax3.transAxes)
        ax3.set_title('(C) Loss Decomposition', fontsize=14, fontweight='bold')

    ax4 = axes[1, 1]
    
    # Compute gradient (finite difference)
    grad_b = np.gradient(smoothed_b)
    grad_p = np.gradient(smoothed_p)
    
    ax4.plot(steps_b, np.abs(grad_b), color='blue', linewidth=2, label='Baseline |dL/dt|', alpha=0.7)
    ax4.plot(steps_p, np.abs(grad_p), color='red', linewidth=2, label='PAC-Bayes |dL/dt|', alpha=0.7)
    
    ax4.set_xlabel('Training Step', fontsize=12)
    ax4.set_ylabel('Absolute Loss Gradient', fontsize=12)
    ax4.set_title('(D) Convergence Rate', fontsize=14, fontweight='bold')
    ax4.legend(loc='upper right')
    ax4.grid(True, alpha=0.3)
    ax4.set_yscale('log')  # Log scale for better visualization
    
    plt.tight_layout()
    

    output_path = os.path.join(output_dir, "pac_bayes_comparison.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Plot saved to {output_path}")

    stats_path = os.path.join(output_dir, "comparison_stats.txt")
    with open(stats_path, 'w', encoding='utf-8') as f:
        f.write("=== PAC-Bayes vs Baseline Comparison Stats ===\n\n")
        
        f.write(f"Baseline:\n")
        f.write(f"  Total Steps: {len(steps_b)}\n")
        f.write(f"  Final Loss: {smoothed_b[-1]:.4f}\n")
        f.write(f"  Avg Variance: {avg_var_b:.4f}\n")
        f.write(f"  Avg |Gradient|: {np.mean(np.abs(grad_b)):.6f}\n\n")
        
        f.write(f"PAC-Bayes:\n")
        f.write(f"  Total Steps: {len(steps_p)}\n")
        f.write(f"  Final Loss: {smoothed_p[-1]:.4f}\n")
        f.write(f"  Avg Variance: {avg_var_p:.4f}\n")
        f.write(f"  Avg |Gradient|: {np.mean(np.abs(grad_p)):.6f}\n\n")
        
        f.write(f"Improvement:\n")
        f.write(f"  Variance Reduction: {reduction:.2f}%\n")
        
        if smoothed_b[-1] > 0:
            loss_improvement = (smoothed_b[-1] - smoothed_p[-1]) / smoothed_b[-1] * 100
            f.write(f"  Final Loss Improvement: {loss_improvement:.2f}%\n")
    
    print(f"✓ Stats saved to {stats_path}")
    
    plt.show()

def plot_single_run(csv_path, output_dir="plots"):

    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loading training data: {csv_path}")
    df = pd.read_csv(csv_path)

    has_pac = 'reg_loss' in df.columns and df['reg_loss'].sum() > 0
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'Training Analysis {"(PAC-Bayes Enabled)" if has_pac else "(Baseline)"}', fontsize=16, fontweight='bold')
    
    steps = df['step'].values
    total_loss = df['total_loss'].values
    smoothed_loss = smooth_curve(total_loss, weight=0.95)

    ax1 = axes[0, 0]
    ax1.plot(steps, total_loss, alpha=0.3, color='blue', linewidth=0.5, label='Raw Loss')
    ax1.plot(steps, smoothed_loss, color='blue', linewidth=2, label='Smoothed Loss')
    ax1.set_xlabel('Training Step', fontsize=12)
    ax1.set_ylabel('Total Loss', fontsize=12)
    ax1.set_title('(A) Total Loss Curve', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2 = axes[0, 1]
    var = compute_variance(total_loss, window=100)
    ax2.plot(steps, var, color='blue', linewidth=2, label='Loss Variance', alpha=0.8)
    ax2.set_xlabel('Training Step', fontsize=12)
    ax2.set_ylabel('Loss Variance (Window=100)', fontsize=12)
    ax2.set_title('(B) Loss Variance (Smoothness)', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    

    ax3 = axes[1, 0]
    if has_pac:
        query_loss = df['query_loss'].values
        reg_loss = df['reg_loss'].values
        
        query_smooth = smooth_curve(query_loss, weight=0.95)
        reg_smooth = smooth_curve(reg_loss, weight=0.95)
        
        ax3.plot(steps, query_smooth, color='green', linewidth=2, label='Query Loss')
        ax3.plot(steps, reg_smooth, color='orange', linewidth=2, label='Regularization Loss')
        ax3.plot(steps, smoothed_loss, color='red', linewidth=2, linestyle='--', label='Total Loss', alpha=0.7)
        
        ax3.set_xlabel('Training Step', fontsize=12)
        ax3.set_ylabel('Loss Value', fontsize=12)
        ax3.set_title('(C) Loss Decomposition', fontsize=14, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Stats
        textstr = f'PAC-Bayes Stats:\\nAvg Query Loss: {np.mean(query_loss):.4f}\\nAvg Reg Loss: {np.mean(reg_loss):.4f}\\nReg Ratio: {np.mean(reg_loss)/np.mean(total_loss)*100:.1f}%'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        ax3.text(0.05, 0.95, textstr, transform=ax3.transAxes, fontsize=10,
                 verticalalignment='top', bbox=props)
    else:
        ax3.text(0.5, 0.5, 'PAC-Bayes not enabled\\n(reg_loss = 0)', 
                 ha='center', va='center', fontsize=14, transform=ax3.transAxes)
        ax3.set_title('(C) Loss Decomposition', fontsize=14, fontweight='bold')
    

    ax4 = axes[1, 1]
    grad = np.gradient(smoothed_loss)
    ax4.plot(steps, np.abs(grad), color='blue', linewidth=2, label='|dL/dt|', alpha=0.7)
    ax4.set_xlabel('Training Step', fontsize=12)
    ax4.set_ylabel('Absolute Loss Gradient', fontsize=12)
    ax4.set_title('(D) Convergence Rate', fontsize=14, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.set_yscale('log')
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, "training_analysis.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\\n✓ Plot saved to {output_path}")
    
    plt.show()

def main():
    parser = argparse.ArgumentParser(description="Plot Training Curves for PAC-Bayes Analysis")
    parser.add_argument("--baseline", type=str, help="Path to baseline loss CSV (for comparison mode)")
    parser.add_argument("--pacbayes", type=str, help="Path to PAC-Bayes loss CSV (for comparison mode)")
    parser.add_argument("--single", type=str, help="Path to single training CSV (for single run analysis)")
    parser.add_argument("--output_dir", type=str, default="plots", help="Output directory for plots")
    
    args = parser.parse_args()
    

    if args.single:
        plot_single_run(args.single, args.output_dir)

    elif args.baseline and args.pacbayes:
        plot_comparison(args.baseline, args.pacbayes, args.output_dir)
    else:
        print("Error: Please provide either --single <csv> or both --baseline <csv> and --pacbayes <csv>")
        print("\\nExamples:")

        print("  python plot_training_curves.py --single output/training_loss_history.csv")

        print("  python plot_training_curves.py --baseline baseline.csv --pacbayes pacbayes.csv")

if __name__ == "__main__":
    main()
