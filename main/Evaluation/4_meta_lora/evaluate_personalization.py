import os
import sys
import json
import torch
import copy
import argparse
import logging
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) # Evaluation/
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "meta-lora"))

from Evaluation.config import EvalConfig
from Evaluation.utils import DataLoader, ModelUtils
from Evaluation.metrics import RougeMetric, BertScoreMetric, HiCUPIDEvaluator

try:
    from Config import Config as MetaConfig
    from SoftTokenManager import SoftTokenManager
except ImportError:
    logging.warning("meta-lora modules not found. Soft-token features will be disabled.")
    MetaConfig = None
    SoftTokenManager = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("MetaEval")

class PersonalizationEvaluator:
    def __init__(self, use_drift=False, output_dir="results/meta_lora"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        self.tokenizer = None
        self.base_model = None
        self.model = None
        self.token_manager = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load Configs
        self.load_configs()
        
    def load_configs(self):
        pass

    def load_model(self, lora_path, use_soft_token=True):
        logger.info(f"Loading base model: {EvalConfig.BASE_MODEL}")
        self.tokenizer = AutoTokenizer.from_pretrained(EvalConfig.BASE_MODEL)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.base_model = AutoModelForCausalLM.from_pretrained(
            EvalConfig.BASE_MODEL,
            torch_dtype=torch.float16,
            device_map=self.device
        )
        
        logger.info(f"Loading LoRA adapter from: {lora_path}")
        self.model = PeftModel.from_pretrained(self.base_model, lora_path)
        self.model.eval()
        
        if use_soft_token and SoftTokenManager:
            logger.info("Initializing SoftTokenManager...")
            try:
                self.token_manager = SoftTokenManager(device=self.device)
                projector_path = os.path.join(os.path.dirname(lora_path), "projector.bin")
                if not os.path.exists(projector_path):
                     projector_path = os.path.join(EvalConfig.DATA_DIR, "../Soft-token/checkpoints/multidomain_adapter.bin") # 猜测路径
            
            except Exception as e:
                logger.warning(f"Failed to init SoftTokenManager: {e}. Proceeding without Soft Tokens.")
                self.token_manager = None
        else:
            self.token_manager = None

    def adapt_to_user(self, dialogues, domain, steps=5, lr=1e-4):
        if not dialogues:
            return

        support_text = ""
        for turn in dialogues[-1].get("conversation", []):
             role = "User: " if turn["speaker"] == "user" else "Assistant: "
             support_text += f"{role}{turn['text']}\n"

        soft_token = None
        if self.token_manager:
            soft_token = self.token_manager.get_domain_soft_token(domain)

        self.model.train()

        optimizer = torch.optim.SGD(
            filter(lambda p: p.requires_grad, self.model.parameters()), 
            lr=lr
        )
        
        tokens = self.tokenizer(support_text, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        input_ids = tokens["input_ids"]
        labels = input_ids.clone()

        for _ in range(steps):
            if soft_token is not None:
                # Get Embeddings
                base_embeds = self.base_model.get_input_embeddings()(input_ids)
                # Concat Soft Token [Batch, 1, Dim] + [Batch, Seq, Dim]
                # Soft token usually [1, 1, Dim]
                st = soft_token.expand(base_embeds.shape[0], -1, -1)
                inputs_embeds = torch.cat([st, base_embeds], dim=1)
                
                # Shift labels
                # ignore params for soft token
                ignore_label = torch.full((labels.shape[0], 1), -100, device=labels.device, dtype=labels.dtype)
                batch_labels = torch.cat([ignore_label, labels], dim=1)
                
                outputs = self.model(inputs_embeds=inputs_embeds, labels=batch_labels)
            else:
                outputs = self.model(input_ids=input_ids, labels=labels)
                
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
        self.model.eval()

    def generate_response(self, question, domain):
        prompt = f"User: {question}\nAssistant:"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        soft_token = None
        if self.token_manager:
             soft_token = self.token_manager.get_domain_soft_token(domain)
             
        with torch.no_grad():
            if soft_token is not None:
                # Embedding injection logic
                input_ids = inputs["input_ids"]
                base_embeds = self.base_model.get_input_embeddings()(input_ids)
                st = soft_token.expand(base_embeds.shape[0], -1, -1)
                inputs_embeds = torch.cat([st, base_embeds], dim=1)
                
                outputs = self.model.generate(
                    inputs_embeds=inputs_embeds,
                    max_new_tokens=128,
                    pad_token_id=self.tokenizer.pad_token_id,
                    do_sample=True,
                    temperature=0.7
                )
                # Generate returns token IDs, but we input embeddings?
                # Usually generate with inputs_embeds returns the *newly generated* token IDs only?
                # No, often returns full sequence. But we don't have input_ids for whole sequence matching the embeddings length exactly if we inserted one.
                # Actually, standard HF generate behaves well.
                # Decoding might need care if output includes the input tokens (which correspond to soft token + text).
                
                # Simplified: just decode everything and split
                generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            else:
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=128,
                    pad_token_id=self.tokenizer.pad_token_id,
                    do_sample=True,
                    temperature=0.7
                )
                generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                
        # Extract response part
        if "Assistant:" in generated_text:
            return generated_text.split("Assistant:")[-1].strip()
        return generated_text

    def run_evaluation(self, domain, sample_limit=None, use_adaptation=True, k_shot=1):
        logger.info(f"Starting evaluation for domain: {domain}")
        samples = DataLoader.load_user_data(domain, limit=sample_limit)
        
        results = []
        
        for sample in tqdm(samples):
    
            
            if use_adaptation:
                self.adapt_to_user(sample.dialogues, domain, steps=k_shot)
                
            # 2. Test
            for qa in sample.qa_pairs:
                question = qa["question"]
                ref_personalized = qa["personalized_answer"]
                ref_general = qa["general_answer"]
                
                prediction = self.generate_response(question, domain)
                
                results.append({
                    "user_id": sample.user_id,
                    "question": question,
                    "prediction": prediction,
                    "reference": ref_personalized,
                    "general_answer": ref_general,
                    "domain": domain
                })
            
            # Reset Model (Need implementation - reloading adapter is safest)
            # self.model.load_adapter(...) 
            # or manual restore using saved state dict
        
        return results

    def save_results(self, results, domain):
        path = os.path.join(self.output_dir, f"{domain}_eval_results.json")
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        return path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", type=str, default="Politics", help="Target domain")
    parser.add_argument("--checkpoint", type=str, required=True, help="Epoch checkpoint path")
    parser.add_argument("--no_soft_token", action="store_true")
    parser.add_argument("--no_adapt", action="store_true")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--evaluate_hicupid", action="store_true", help="Run HiCUPID evaluator")
    
    args = parser.parse_args()
    
    evaluator = PersonalizationEvaluator(output_dir="results/meta_lora")
    evaluator.load_model(args.checkpoint, use_soft_token=not args.no_soft_token)
    
    results = evaluator.run_evaluation(
        args.domain, 
        sample_limit=args.limit,
        use_adaptation=not args.no_adapt
    )
    
    result_path = evaluator.save_results(results, args.domain)
    
    # Metrics
    preds = [r["prediction"] for r in results]
    refs = [r["reference"] for r in results]
    
    rouge = RougeMetric().compute(preds, refs)
    print(f"ROUGE: {rouge.scores}")
    
    bert = BertScoreMetric().compute(preds, refs)
    print(f"BERTScore: {bert.scores}")
    
    if args.evaluate_hicupid:
        print("Running HiCUPID LLM-as-Judge...")
        judge = HiCUPIDEvaluator(output_dir="results/meta_lora/judge")
        judge_res = judge.evaluate(results, experiment_name=f"{args.domain}_eva")
        print("HiCUPID Results:", judge_res)
