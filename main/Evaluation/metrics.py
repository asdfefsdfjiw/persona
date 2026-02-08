import os
import json
import logging
import subprocess
import tempfile
import shutil
from typing import List, Dict, Union, Any, Optional
from dataclasses import dataclass

try:
    import evaluate
    from rouge_score import rouge_scorer
    import numpy as np
except ImportError:
    pass  # Allow usage without these if only using HiCUPID evaluator

import torch
from datasets import Dataset

from .config import EvalConfig

logger = logging.getLogger("EvalMetrics")

@dataclass
class MetricResult:
    scores: Dict[str, float]
    details: Optional[Dict[str, Any]] = None

class BaseMetric:
    def compute(self, predictions: List[str], references: List[str]) -> MetricResult:
        raise NotImplementedError

class RougeMetric(BaseMetric):
    def __init__(self):
        try:
            self.scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        except NameError:
            logger.warning("rouge_score library not found. ROUGE metric will fail.")
            
    def compute(self, predictions: List[str], references: List[str]) -> MetricResult:
        rouge1, rouge2, rougeL = [], [], []
        
        for pred, ref in zip(predictions, references):
            scores = self.scorer.score(ref, pred)
            rouge1.append(scores['rouge1'].fmeasure)
            rouge2.append(scores['rouge2'].fmeasure)
            rougeL.append(scores['rougeL'].fmeasure)
            
        return MetricResult(
            scores={
                "rouge1": float(np.mean(rouge1)),
                "rouge2": float(np.mean(rouge2)),
                "rougeL": float(np.mean(rougeL))
            }
        )

class BertScoreMetric(BaseMetric):
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        try:
            self.bert_score = evaluate.load("bertscore")
        except Exception:
            logger.warning("evaluate/bert_score load failed.")
            self.bert_score = None

    def compute(self, predictions: List[str], references: List[str]) -> MetricResult:
        if not self.bert_score:
            return MetricResult(scores={})
            
        results = self.bert_score.compute(
            predictions=predictions, 
            references=references, 
            lang="en", 
            device=self.device
        )
        
        return MetricResult(
            scores={
                "bertscore_f1": float(np.mean(results['f1'])),
                "bertscore_precision": float(np.mean(results['precision'])),
                "bertscore_recall": float(np.mean(results['recall']))
            }
        )

class HiCUPIDEvaluator:

    def __init__(self, output_dir: str = "P_eva"):
        self.output_dir = output_dir
        self.model_path = EvalConfig.HICUPID_MODEL_PATH
        self.hicupid_root = EvalConfig.HICUPID_ROOT
        
        if not os.path.exists(self.model_path):
            logger.warning(f"HiCUPID model path not found: {self.model_path}")

    def evaluate(self, 
                 samples: List[Dict[str, Any]], 
                 experiment_name: str = "exp_result",
                 gpu_id: str = "0") -> Dict[str, Any]:

        temp_dir = tempfile.mkdtemp()
        dataset_path = os.path.join(temp_dir, "infer_result")
        
        try:

            ds_data = {
                "instruction": [s.get("question", "") or s.get("instruction", "") for s in samples],
                "input": [s.get("input", "") for s in samples],
                "output": [s.get("prediction", "") or s.get("output", "") for s in samples],
                "reference": [s.get("reference", "") for s in samples],
                "split": ["test"] * len(samples) 
            }
            dataset = Dataset.from_dict(ds_data)
            dataset.save_to_disk(dataset_path)
            logger.info(f"Saved temporary inference results to {dataset_path}")
            
      
            config_yaml = os.path.join(self.hicupid_root, "configs", "evaluate_hf.yaml")
            acc_yaml = os.path.join(self.hicupid_root, "configs", "accelerate", "single_gpu.yaml")
            
            save_dir = os.path.join(self.output_dir, experiment_name)
            
            cmd = [
                "accelerate", "launch",
                "--config_file", acc_yaml,
                "-m", "src.evaluate_hf",
                "--config", config_yaml,
                "--dataset", dataset_path,
                "--model", self.model_path,
                "--save_dir", save_dir
            ]
            
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu_id
            env["PYTHONPATH"] = f"{self.hicupid_root}" + os.pathsep + env.get("PYTHONPATH", "")
            
            logger.info(f"Running HiCUPID evaluation command: {' '.join(cmd)}")
            
            result = subprocess.run(
                cmd, 
                env=env, 
                cwd=self.hicupid_root,
                check=True,
                capture_output=True,
                text=True
            )
            
            logger.info("HiCUPID evaluation completed successfully.")

            results = self._parse_results(save_dir)
            return results
            
        except subprocess.CalledProcessError as e:
            logger.error(f"HiCUPID evaluation failed: {e.stderr}")
            return {"error": str(e), "stderr": e.stderr}
        except Exception as e:
            logger.error(f"Error during HiCUPID evaluation: {str(e)}")
            return {"error": str(e)}
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)
            
    def _parse_results(self, save_dir: str) -> Dict[str, Any]:

        results = {}
        if not os.path.exists(save_dir):
            return results
            
        for fname in os.listdir(save_dir):
            if fname.endswith(".json") or fname.endswith(".txt"):
                path = os.path.join(save_dir, fname)
                try:
                    with open(path, 'r') as f:
                        if fname.endswith(".json"):
                            data = json.load(f)
                            results[fname] = data
                        else:
                            content = f.read()
                            results[fname] = content
                except Exception:
                    pass
        return results

