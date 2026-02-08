
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import copy

from Config import Config
from SoftTokenManager import SoftTokenManager
from LLMTaskLoader import LLMTaskLoader



def simple_adapt_step(model, tokenizer, support_data, device, lr=1e-4):

    model.train() 

    
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    
    input_text = support_data[0]['input']
    label_text = support_data[0]['output']
    
    full_prompt = f"{input_text}{label_text}"
    inputs = tokenizer(full_prompt, return_tensors="pt").to(device)
    

    input_len = len(tokenizer(input_text)['input_ids'])
    labels = inputs['input_ids'].clone()

    outputs = model(**inputs, labels=labels)
    loss = outputs.loss
    loss.backward()
    

    optimizer.step()
    optimizer.zero_grad()
    
    return loss.item()

def main():
    cfg = Config()
    device = cfg.device
    print(f"Running Inference Check on {device}...")


    print("Loading Base Model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model_path,
        torch_dtype=torch.float16,
        device_map=device
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    meta_lora_path = f"{cfg.output_dir}/epoch_5"
    print(f"Loading Meta-LoRA from {meta_lora_path}...")
    

    model = PeftModel.from_pretrained(base_model, meta_lora_path)
    model.to(device)
    
    print("Model Loaded. Ready to test adaptation.")

    
    test_domain = "Politics"

    support_example = {
        "input": "User: What is the primary function of the legislative branch?\nAssistant:",
        "output": " The legislative branch is responsible for making statutory laws."
    }
    

    query_input = "User: How does a bill become a law?\nAssistant:"

    model.eval()
    inputs = tokenizer(query_input, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=50)
        print("Response:", tokenizer.decode(outputs[0], skip_special_tokens=True))

    
    model.train()

    lr = 1e-4
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=lr)
    
    # Forward
    full_text = support_example['input'] + support_example['output']
    enc = tokenizer(full_text, return_tensors="pt").to(device)
    labels = enc['input_ids'].clone()
    

    loss = model(**enc, labels=labels).loss
    print(f"Adaptation Loss: {loss.item():.4f}")
    
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    
    print("Adaptation Done! (Model parameters updated for this user)")


    model.eval()
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=50)
        print("Response:", tokenizer.decode(outputs[0], skip_special_tokens=True))

if __name__ == "__main__":
    main()
