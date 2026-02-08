import sys
import os


sys.path.insert(0, os.path.join(os.path.dirname(__file__), "meta-lora-qwen"))


try:
    from Config4qwen import Config
    from SoftTokenManager4qwen import SoftTokenManager
    
except Exception as e:
    
    import traceback
    traceback.print_exc()
    sys.exit(1)


try:
    cfg = Config()
    print(f"  use_domain_soft_token = {cfg.use_domain_soft_token}")
    mgr = SoftTokenManager(cfg, llama_embed_dim=4096)
    
except Exception as e:
    import traceback
    traceback.print_exc()
    sys.exit(1)

try:
    result = mgr.get_domain_soft_token("Car", return_info=False)
    
except Exception as e:
    import traceback
    traceback.print_exc()


try:
    result = mgr.get_domain_soft_token("Car", return_info=True)
    
    if result is None:
        sys.exit(1)
    
    if not isinstance(result, tuple):
        sys.exit(1)
    
    if len(result) != 2:
        sys.exit(1)

    try:
        soft_token, st_info = result
    except ValueError as ve:
        sys.exit(1)
        
except Exception as e:
    import traceback
    traceback.print_exc()
    sys.exit(1)

try:
    domain_name = "Car"

    try:
        soft_token, st_info = mgr.get_domain_soft_token(domain_name, return_info=True)
    except Exception as e:
        soft_token = None
        st_info = {"domain": domain_name, "error": str(e)}

    metadata = {}
    metadata['soft_token_info'] = st_info
    print(f"  metadata: {metadata}")
    
except NameError as ne:
    print(f"✗ NameError: {ne}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
except Exception as e:
    import traceback
    traceback.print_exc()
    sys.exit(1)
