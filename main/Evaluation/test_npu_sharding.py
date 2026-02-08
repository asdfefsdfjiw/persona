#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test script to verify NPU sharding is working correctly.
Run this before the full evaluation to ensure both NPUs are being used.
"""

import os
import torch
import torch_npu
from transformers import AutoTokenizer, AutoModelForCausalLM

def check_npu_availability():
    """Check if NPUs are available."""
    print("="*60)
    print("NPU Availability Check")
    print("="*60)
    
    try:
        npu_count = torch.npu.device_count()
        print(f"✓ NPU device count: {npu_count}")
        
        for i in range(npu_count):
            props = torch.npu.get_device_properties(i)
            print(f"\nNPU {i}:")
            print(f"  Name: {props.name}")
            print(f"  Total memory: {props.total_memory / (1024**3):.2f} GB")
        
        return npu_count >= 2
    except Exception as e:
        print(f"✗ Error checking NPU: {e}")
        return False


def test_device_map_sharding(model_path: str):
    """Test if model is correctly sharded across NPUs."""
    print("\n" + "="*60)
    print("Testing Device Map Sharding")
    print("="*60)
    
    try:
        # Check environment variable
        visible_devices = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "Not Set")
        print(f"ASCEND_RT_VISIBLE_DEVICES: {visible_devices}")
        
        # Set up max_memory for sharding
        max_memory = {
            0: "56GiB",
            1: "56GiB",
            "cpu": "160GiB"
        }
        
        print(f"\nLoading model from: {model_path}")
        print("With device_map='auto' and max_memory constraints...")
        
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            device_map="auto",
            max_memory=max_memory,
        ).eval()
        
        print("\n✓ Model loaded successfully")
        
        # Check device map
        if hasattr(model, "hf_device_map"):
            device_counts = {}
            for layer, dev in model.hf_device_map.items():
                dev_str = str(dev)
                device_counts[dev_str] = device_counts.get(dev_str, 0) + 1
            
            print("\nDevice Map Summary:")
            for dev, count in sorted(device_counts.items()):
                print(f"  {dev}: {count} layers")
            
            # Check if using multiple NPUs
            npu_devices = [d for d in device_counts.keys() if d.isdigit() or 'npu' in d.lower()]
            if len(npu_devices) >= 2:
                print(f"\n✓ SUCCESS: Model is sharded across {len(npu_devices)} NPU devices")
                return True
            elif len(npu_devices) == 1:
                print(f"\n⚠ WARNING: Model only uses 1 NPU. It may fit in a single device.")
                print("  Possible reasons:")
                print("  1. Model is small enough to fit in one NPU")
                print("  2. max_memory constraints are too loose")
                print("  3. Try reducing --hf_max_mem_gib (e.g., to 30 or 40)")
                return False
            else:
                print(f"\n✗ ERROR: No NPU devices in device map!")
                return False
        else:
            print("\n✗ ERROR: No device map found!")
            return False
            
    except Exception as e:
        print(f"\n✗ Error during testing: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_memory_usage():
    """Check memory usage on both NPUs."""
    print("\n" + "="*60)
    print("NPU Memory Usage")
    print("="*60)
    
    try:
        for device_id in [0, 1]:
            try:
                torch.npu.set_device(device_id)
                allocated = torch.npu.memory_allocated(device_id) / (1024**3)
                reserved = torch.npu.memory_reserved(device_id) / (1024**3)
                print(f"NPU {device_id}:")
                print(f"  Allocated: {allocated:.2f} GB")
                print(f"  Reserved: {reserved:.2f} GB")
            except Exception as e:
                print(f"NPU {device_id}: Not available or error - {e}")
    except Exception as e:
        print(f"Error checking memory: {e}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Test NPU sharding configuration")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the model")
    args = parser.parse_args()
    
    print("NPU Sharding Test Script")
    print("="*60)
    
    # Step 1: Check NPU availability
    if not check_npu_availability():
        print("\n✗ FAILED: NPU not available or insufficient NPUs")
        return
    
    # Step 2: Check memory before loading
    check_memory_usage()
    
    # Step 3: Test sharding
    success = test_device_map_sharding(args.model_path)
    
    # Step 4: Check memory after loading
    check_memory_usage()
    
    # Summary
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    if success:
        print("✓ All tests passed! NPU sharding is working correctly.")
        print("\nYou can now run the evaluation with:")
        print("  python evaluate_cd_personalization_2npu_en_v2.py \\")
        print("    --use_judge --hf_npu_shard \\")
        print(f"    --hf_model_path {args.model_path} \\")
        print("    --batch_size 4")
    else:
        print("⚠ Tests indicate potential issues with NPU sharding.")
        print("\nTroubleshooting tips:")
        print("1. Set environment variable: export ASCEND_RT_VISIBLE_DEVICES=0,1")
        print("2. Reduce max_memory: --hf_max_mem_gib 30")
        print("3. Check if model is large enough to require 2 NPUs")
        print("4. Verify torch_npu and accelerate are installed correctly")


if __name__ == "__main__":
    main()
