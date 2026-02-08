import sys
import os
import argparse
import subprocess
import logging
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Ablation")

def run_cmd(cmd):
    logger.info(f"Running: {cmd}")
    subprocess.run(cmd, shell=True, check=True)

def ablation_study(checkpoint, domain="Politics"):
    base_cmd = f"python evaluate_personalization.py --checkpoint {checkpoint} --domain {domain} --limit 20"
    
    results = {}
    
    
    print("\n[Exp 1] Full Method...")
    try:
        run_cmd(f"{base_cmd}") # Defaults
        # Check result file
        res_file = f"results/meta_lora/{domain}_eval_results.json"
        
       
        results["Full"] = "Done"
    except Exception as e:
        results["Full"] = "Failed"


    print("\n[Exp 2] w/o Soft-token...")
    try:
        run_cmd(f"{base_cmd} --no_soft_token")
        results["No-SoftToken"] = "Done"
    except:
        results["No-SoftToken"] = "Failed"

    print("\n[Exp 3] Zero-shot (No Adaptation)...")
    try:
        run_cmd(f"{base_cmd} --no_adapt")
        results["Zero-Shot"] = "Done"
    except:
        results["Zero-Shot"] = "Failed"

    print("\n" + "="*40)
    print("Ablation Study Status")
    print("="*40)
    print(json.dumps(results, indent=2))
    print("\nPlease check 'results/meta_lora/' for detailed boolean/metric files.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--domain", default="Politics")
    args = parser.parse_args()
    
    ablation_study(args.checkpoint, args.domain)
