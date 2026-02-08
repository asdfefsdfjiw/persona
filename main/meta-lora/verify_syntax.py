#!/usr/bin/env python3
import ast

try:
    with open('single_domain_inference.py', 'r', encoding='utf-8') as f:
        code = f.read()
    ast.parse(code)

    print("python single_domain_inference.py --domain Major --few_shot --few_shot_k 5 --limit 1")
    
except SyntaxError as e:
    print(f"✗ syntax error: {e}")
    exit(1)
except FileNotFoundError:
    print("✗ no file: single_domain_inference.py")
    exit(1)
