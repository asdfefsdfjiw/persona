"""
Ablation Study Results Analyzer
Extracts and compares metrics across different soft-token configurations
"""
import os
import json
import argparse
from pathlib import Path
import re

def extract_final_loss(log_file):
    """Extract final training loss from log file"""
    try:
        with open(log_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        # Find last logged loss
        for line in reversed(lines):
            if "'loss':" in line:
                match = re.search(r"'loss':\s*([\d.]+)", line)
                if match:
                    return float(match.group(1))
        return None
    except Exception as e:
        print(f"Error reading {log_file}: {e}")
        return None

def extract_training_time(log_file):
    """Extract total training time"""
    try:
        with open(log_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Look for completion message or training time
        match = re.search(r"Training completed in ([\d.]+) seconds", content)
        if match:
            return float(match.group(1))
        return None
    except:
        return None

def count_parameters(checkpoint_dir):
    """Count trainable parameters from checkpoint"""
    try:
        import torch
        adapter_path = os.path.join(checkpoint_dir, 'multidomain_adapter.bin')
        if os.path.exists(adapter_path):
            state_dict = torch.load(adapter_path, map_location='cpu')
            total_params = sum(p.numel() for p in state_dict.values())
            return total_params
        return None
    except Exception as e:
        print(f"Error counting parameters: {e}")
        return None

def analyze_ablation_results(results_dir, output_file):
    """Analyze all ablation experiment results"""
    results_dir = Path(results_dir)
    
    summary = {
        "experiment": "Soft-Token Ablation Study",
        "results": []
    }
    
    # Find all experiment directories
    exp_dirs = sorted([d for d in results_dir.iterdir() if d.is_dir() and d.name.startswith('num_tokens_')])
    
    for exp_dir in exp_dirs:
        # Extract token count from directory name
        match = re.search(r'num_tokens_(\d+)', exp_dir.name)
        if not match:
            continue
        
        num_tokens = int(match.group(1))
        log_file = exp_dir / 'training.log'
        
        result = {
            "num_soft_tokens": num_tokens,
            "checkpoint_path": str(exp_dir)
        }
        
        # Extract metrics
        if log_file.exists():
            final_loss = extract_final_loss(log_file)
            training_time = extract_training_time(log_file)
            
            result["final_loss"] = final_loss
            result["training_time_seconds"] = training_time
        
        # Count parameters
        param_count = count_parameters(exp_dir)
        if param_count:
            result["trainable_parameters"] = param_count
        
        summary["results"].append(result)
        
        print(f"✓ Processed: N={num_tokens}, Loss={result.get('final_loss', 'N/A')}")
    
    # Find best configuration
    valid_results = [r for r in summary["results"] if r.get("final_loss") is not None]
    if valid_results:
        best_result = min(valid_results, key=lambda x: x["final_loss"])
        summary["best_configuration"] = {
            "num_soft_tokens": best_result["num_soft_tokens"],
            "final_loss": best_result["final_loss"]
        }
        print(f"\n★ Best Configuration: N={best_result['num_soft_tokens']} with Loss={best_result['final_loss']:.4f}")
    
    # Save summary
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Summary saved to: {output_path}")
    
    # Generate LaTeX table
    generate_latex_table(summary, output_path.parent / 'ablation_table.tex')

def generate_latex_table(summary, output_file):
    """Generate LaTeX table for paper"""
    latex = []
    latex.append("\\begin{table}[t]")
    latex.append("\\centering")
    latex.append("\\caption{Ablation Study: Impact of Soft-Token Count on Model Performance}")
    latex.append("\\label{tab:ablation_soft_tokens}")
    latex.append("\\begin{tabular}{cccc}")
    latex.append("\\toprule")
    latex.append("\\# Soft Tokens & Final Loss & Params (M) & Rel. Change \\\\")
    latex.append("\\midrule")
    
    results = sorted(summary["results"], key=lambda x: x["num_soft_tokens"])
    baseline_loss = None
    
    for r in results:
        num_tokens = r["num_soft_tokens"]
        loss = r.get("final_loss", "N/A")
        params = r.get("trainable_parameters", "N/A")
        
        if params != "N/A":
            params_m = f"{params / 1e6:.2f}"
        else:
            params_m = "N/A"
        
        if loss != "N/A":
            if baseline_loss is None:
                baseline_loss = loss
                rel_change = "-"
            else:
                rel_change = f"{((loss - baseline_loss) / baseline_loss * 100):+.1f}\\%"
            
            loss_str = f"{loss:.4f}"
        else:
            loss_str = "N/A"
            rel_change = "N/A"
        
        latex.append(f"{num_tokens} & {loss_str} & {params_m} & {rel_change} \\\\")
    
    latex.append("\\bottomrule")
    latex.append("\\end{tabular}")
    latex.append("\\end{table}")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(latex))
    
    print(f"✓ LaTeX table saved to: {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, required=True, help="Directory containing ablation results")
    parser.add_argument("--output_file", type=str, required=True, help="Output summary JSON file")
    args = parser.parse_args()
    
    analyze_ablation_results(args.results_dir, args.output_file)
