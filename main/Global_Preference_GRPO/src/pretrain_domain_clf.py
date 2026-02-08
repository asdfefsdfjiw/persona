import torch
try:
    import torch_npu
    from torch_npu.contrib import transfer_to_npu
except ImportError:
    pass
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, AdamW
import json
import argparse
from tqdm import tqdm
import os
import random
import numpy as np
from collections import defaultdict
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import re
import glob

def get_device():
    if hasattr(torch, 'npu') and torch.npu.is_available():
        return torch.device("npu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 1. Loss Function: Supervised Contrastive Loss ---
class SupConLoss(nn.Module):
    """
    Supervised Contrastive Learning: https://arxiv.org/pdf/2004.11362.pdf
    """
    def __init__(self, temperature=0.07, contrast_mode='all',
                 base_temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, features, labels=None, mask=None):
        device = features.device
        
        if len(features.shape) < 3:
            features = features.unsqueeze(1)

        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both `labels` and `mask`')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        
        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError('Unknown mode: {}'.format(self.contrast_mode))

        # Compute logits
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature)
        
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        mask = mask.repeat(anchor_count, contrast_count)
        
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)

        mask_sum = mask.sum(1)
        mask_sum[mask_sum == 0] = 1.0
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask_sum

        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss

# --- 2. Model: Encoder + Projector + Classifier ---
class ContrastiveDomainClassifier(nn.Module):
    def __init__(self, num_domains, model_name="distilbert-base-uncased"):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.hidden_size = self.encoder.config.hidden_size
        
        # Projection head for Contrastive Learning
        self.projector = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, 128)
        )
        
        # Classification head
        self.classifier = nn.Linear(self.hidden_size, num_domains)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_emb = outputs.last_hidden_state[:, 0, :]
        
        proj_feat = self.projector(cls_emb)
        proj_feat = F.normalize(proj_feat, dim=1)
        
        logits = self.classifier(cls_emb)
        
        return cls_emb, proj_feat, logits

# --- 3. PKSampler ---
class PKSampler(torch.utils.data.Sampler):
    def __init__(self, data_source, p, k):
        self.data_source = data_source
        self.p = p
        self.k = k
        self.batch_size = p * k
        
        self.label_to_indices = defaultdict(list)
        for idx, sample in enumerate(data_source):
            self.label_to_indices[sample['label']].append(idx)
            
        self.labels = list(self.label_to_indices.keys())
        
        if len(self.labels) < self.p:
            print(f"Warning: Requested P={self.p} but only found {len(self.labels)} domains. Adjusting P to {len(self.labels)}.")
            self.p = len(self.labels)
            self.batch_size = self.p * self.k

    def __iter__(self):
        num_batches = len(self.data_source) // self.batch_size
        for _ in range(num_batches):
            batch_indices = []
            if len(self.labels) >= self.p:
                selected_classes = random.sample(self.labels, self.p)
            else:
                selected_classes = self.labels 
            
            for cls in selected_classes:
                indices = self.label_to_indices[cls]
                if len(indices) >= self.k:
                    selected_indices = random.sample(indices, self.k)
                else:
                    selected_indices = random.choices(indices, k=self.k)
                batch_indices.extend(selected_indices)
            random.shuffle(batch_indices)
            yield batch_indices

    def __len__(self):
        return len(self.data_source) // self.batch_size

# --- 4. Dataset ---
class DomainDataset(Dataset):
    def __init__(self, data_path, pref_data_path=None, split='train', val_ratio=0.1, min_samples_per_domain=10, seed=42):
        self.samples = []
        self.domain_to_id = {}
        rng = random.Random(seed)
        
        user_data_buffer = defaultdict(lambda: defaultdict(list))
        all_domains = set()
        all_user_ids = set()
        
        # Load from directory
        if os.path.isdir(data_path):
             # Search recursively
            files = glob.glob(os.path.join(data_path, "**/*.jsonl"), recursive=True)
            if not files:
                 # Search top level
                 files = glob.glob(os.path.join(data_path, "*.jsonl"))
        else:
            files = [data_path]
            
        print(f"Scanning {len(files)} files in {data_path}...")
        
        CHUNK_SIZE = 1500
        
        for file_path in files:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if not line.strip(): continue
                    try:
                        item = json.loads(line)
                        uid = item.get('user_id')
                        
                        # Get domain from metadata
                        domain = None
                        if 'metadata' in item and isinstance(item['metadata'], list) and len(item['metadata']) > 0:
                            domain = item['metadata'][0].get('category')
                        
                        if not domain or uid is None: continue
                        
                        all_domains.add(domain)
                        all_user_ids.add(uid)
                        
                        # Get Entities for masking (Domain Agnostic Training)
                        entities = []
                        if 'metadata' in item and isinstance(item['metadata'], list):
                            for m in item['metadata']:
                                if 'entity' in m and m['entity']:
                                    entities.append(m['entity'])
                        
                        # Process Dialogues
                        if 'dialogues' in item:
                            for dialogue in item['dialogues']:
                                conversation = dialogue.get('conversation', [])
                                current_chunk = ""
                                current_chunk_masked = ""
                                
                                for turn in conversation:
                                    role = turn.get('speaker', 'unknown')
                                    text = turn.get('text', '')
                                    
                                    if role.lower() == 'user':
                                        prefix = "User: "
                                    elif role.lower() == 'assistant':
                                        prefix = "Assistant: "
                                    else:
                                        prefix = f"{role}: "
                                        
                                    full_text = f"{prefix}{text}"
                                    full_text_masked = self.mask_entities(full_text, entities)
                                    
                                    if len(current_chunk) + len(full_text) > CHUNK_SIZE:
                                        if current_chunk.strip():
                                            user_data_buffer[uid][domain].append({
                                                'text': current_chunk,
                                                'text_masked': current_chunk_masked,
                                                'type': 'dialogue'
                                            })
                                        current_chunk = full_text
                                        current_chunk_masked = full_text_masked
                                    else:
                                        if current_chunk:
                                            current_chunk += "\n" + full_text
                                            current_chunk_masked += "\n" + full_text_masked
                                        else:
                                            current_chunk = full_text
                                            current_chunk_masked = full_text_masked
                                            
                                if current_chunk.strip():
                                    user_data_buffer[uid][domain].append({
                                        'text': current_chunk,
                                        'text_masked': current_chunk_masked,
                                        'type': 'dialogue'
                                    })

                        # Process QA (General Answers help define domain style)
                        if 'qa' in item:
                            for qa_item in item['qa']:
                                q = qa_item.get('question', '')
                                a = qa_item.get('general_answer', '')
                                if not q: continue
                                
                                full_text = f"Question: {q}\nGeneral Answer: {a}"
                                full_text_masked = self.mask_entities(full_text, entities)
                                
                                user_data_buffer[uid][domain].append({
                                    'text': full_text,
                                    'text_masked': full_text_masked,
                                    'type': 'qa'
                                })
                                
                    except Exception as e:
                        continue

        self.domain_to_id = {d: i for i, d in enumerate(sorted(list(all_domains)))}
        print(f"[{split.upper()}] Found {len(self.domain_to_id)} domains: {list(self.domain_to_id.keys())[:5]}...")
        
        # Split Users
        all_user_ids = sorted(list(all_user_ids))
        rng.shuffle(all_user_ids)
        
        split_idx = int(len(all_user_ids) * (1 - val_ratio))
        if split == 'train':
            target_users = set(all_user_ids[:split_idx])
        else:
            target_users = set(all_user_ids[split_idx:])
            
        print(f"[{split.upper()}] Processing {len(target_users)} users.")

        count = 0
        for uid in target_users:
            for domain, items in user_data_buffer[uid].items():
                label_id = self.domain_to_id[domain]
                for item in items:
                    self.samples.append({
                        'text': item['text'],
                        'text_masked': item['text_masked'],
                        'label': label_id,
                        'domain': domain,
                        'type': item['type']
                    })
                    count += 1
                
        print(f"[{split.upper()}] Loaded {count} samples.")

    def mask_entities(self, text, entities):
        if not entities: return text
        sorted_entities = sorted(list(set(entities)), key=len, reverse=True)
        masked_text = text
        for entity in sorted_entities:
            if not entity: continue
            try:
                # Case insensitive replacement
                pattern = re.compile(re.escape(entity), re.IGNORECASE)
                masked_text = pattern.sub("[ENTITY]", masked_text)
            except:
                pass
        return masked_text

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

def evaluate(model, dataloader, device, criterion_ce, tokenizer):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            texts = batch['text']
            labels = batch['label'].to(device)
            inputs = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            _, _, logits = model(inputs.input_ids, inputs.attention_mask)
            loss = criterion_ce(logits, labels)
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    avg_loss = total_loss / len(dataloader)
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, acc

def train_domain_classifier(args):
    device = get_device()
    print(f"Using device: {device}")
    
    # 1. Prepare Data
    train_dataset = DomainDataset(args.data_path, split='train', val_ratio=0.1)
    val_dataset = DomainDataset(args.data_path, split='val', val_ratio=0.1)
    
    if len(train_dataset) == 0:
        print("Error: No training data found.")
        return

    # PKSampler Logic
    p = min(args.batch_size, len(train_dataset.domain_to_id))
    p = max(p, 2) # At least 2 classes
    k = max(1, args.batch_size // p)
    
    print(f"Sampler Config: P={p}, K={k}, Batch={p*k}")
    
    train_sampler = PKSampler(train_dataset, p=p, k=k)
    train_loader = DataLoader(train_dataset, batch_sampler=train_sampler)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # 2. Model
    print(f"Loading model: {args.model_name_or_path}")
    model = ContrastiveDomainClassifier(num_domains=len(train_dataset.domain_to_id), model_name=args.model_name_or_path).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    
    optimizer = AdamW(model.parameters(), lr=args.lr)
    criterion_ce = nn.CrossEntropyLoss()
    criterion_supcon = SupConLoss(temperature=args.temperature)
    
    best_val_acc = 0.0
    
    print("Starting training...")
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            texts = batch['text']
            texts_masked = batch['text_masked']
            # PKSampler returns indices, DataLoader collates them.
            # batch['label'] is a tensor of labels.
            labels = batch['label'].to(device)
            
            # View 1
            inputs1 = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            # View 2 (Masked)
            inputs2 = tokenizer(texts_masked, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            
            optimizer.zero_grad()
            
            _, proj1, logits1 = model(inputs1.input_ids, inputs1.attention_mask)
            _, proj2, logits2 = model(inputs2.input_ids, inputs2.attention_mask)
            
            # SupCon Loss
            features = torch.stack([proj1, proj2], dim=1)
            loss_supcon = criterion_supcon(features, labels)
            
            # CE Loss
            loss_ce = (criterion_ce(logits1, labels) + criterion_ce(logits2, labels)) / 2
            
            loss = loss_ce + args.lambda_c * loss_supcon
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        avg_loss = total_loss / len(train_loader)
        val_loss, val_acc = evaluate(model, val_loader, device, criterion_ce, tokenizer)
        
        print(f"Epoch {epoch+1}: Train Loss {avg_loss:.4f} | Val Acc {val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs(args.output_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(args.output_dir, "domain_clf_contrastive.pt"))
            print(f"Saved best model (Acc: {best_val_acc:.4f})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--model_name_or_path", type=str, default="distilbert-base-uncased")
    parser.add_argument("--output_dir", type=str, default="./models/domain_clf")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--lambda_c", type=float, default=0.5)
    
    args = parser.parse_args()
    train_domain_classifier(args)
