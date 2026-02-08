#!/usr/bin/env python3

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from Config import Config

def test_return_values():

    
    try:
        from SoftTokenManager import SoftTokenManager

        cfg = Config()
        cfg.use_domain_soft_token = False
        

        manager = SoftTokenManager(cfg, llama_embed_dim=4096)

        result = manager.get_domain_soft_token("Test", return_info=True)
        print(f"  return type: {type(result)}")
        print(f"  return value: {result}")
        
        if result is None:
            print("  error")
            return False
        
        if not isinstance(result, tuple):
            print(f"  return value is not tuple，but {type(result)}")
            return False
            
        if len(result) != 2:
            print(f" the length of tuple is not 2, but {len(result)}")
            return False
            
        soft_token, info = result
        print(f"  ✓ success: soft_token={soft_token}, info={info}")
        

        result2 = manager.get_domain_soft_token("Test", return_info=False)
        print(f"  return type: {type(result2)}")
        print(f"  return value: {result2}")
        
        print("\n✓ success")
        return True
        
    except Exception as e:
        print(f"\n❌ fail: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_return_values()
    sys.exit(0 if success else 1)
