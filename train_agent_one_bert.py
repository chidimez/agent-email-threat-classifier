#!/usr/bin/env python3

"""
Agent One — BERT Training (Binary: phishing vs legitimate)

Assumptions:
- All input CSVs live in:   ./training_data/
- Artifacts output to:      ./agent_one_artifacts/

Run:
  python train_agent_one_bert.py

Notes:
- Expects label 1 = phishing, 0 = legitimate.
- Auto-detects the text and label columns from common names.
"""

import os
import glob
import json
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score, f1_score
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel

# -------------------
# Model definition
# -------------------

class AgentOneBertBinary(nn.Module):
    def __init__(self, bert_name: str = "bert-base-uncased", freeze_bert: bool = True):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_name)
        if freeze_bert:
            for p in self.bert.parameters():
                p.requires_grad = False
        hidden = self.bert.config.hidden_size
        self.classifier = nn.Sequential(
            nn.Linear(hidden, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]  # [CLS]
        return self.classifier(cls)

# -------------------
# Dataset
# -------------------

class TextLabelDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], tokenizer: BertTokenizer, max_length: int):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        t = str(self.texts[idx] or "")
        enc = self.tokenizer(
            t,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)
        label = torch.tensor(float(self.labels[idx]), dtype=torch.float)
        return input_ids, attention_mask, label

# -------------------
# Utilities
# -------------------

CANDIDATE_TEXT_COLS = ["text_combined", "text", "body", "email_text", "message", "content", "raw"]
CANDIDATE_LABEL_COLS = ["label", "target", "y", "is_phishing", "is_spam", "category"]

def load_from_training_folder(folder="./training_data") -> Tuple[List[str], List[int], str, str]:
    csvs = sorted(glob.glob(os.path.join(folder, "*.csv")))
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in {folder}/")

    frames = []
    for p in csvs:
        try:
            df = pd.read_csv(p)
            frames.append(df)
        except Exception as e:
            print(f"[WARN] Skipping {p}: {e}")

    if not frames:
        raise RuntimeError("No readable CSVs in training_data/")

    df_all = pd.concat(frames, axis=0, ignore_index=True)

    # Auto-detect columns
    tcol = next((c for c in CANDIDATE_TEXT_COLS if c in df_all.columns), None)
    lcol = next((c for c in CANDIDATE_LABEL_COLS if c in df_all.columns), None)
    if tcol is None or lcol is None:
        raise ValueError(f"Could not find text/label columns. Available: {list(df_all.columns)}")

    # Clean & ensure ints for labels
    df_all = df_all[[tcol, lcol]].dropna()
    # Map common string labels to 0/1 if needed
    if df_all[lcol].dtype == object:
        m = { "legitimate": 0, "ham": 0, "safe": 0, "phishing": 1, "spam": 1, "malicious": 1 }
        df_all[lcol] = df_all[lcol].map(lambda v: m.get(str(v).strip().lower(), v))
    df_all[lcol] = df_all[lcol].astype(int)

    texts = df_all[tcol].astype(str).tolist()
    labels = df_all[lcol].astype(int).tolist()
    return texts, labels, tcol, lcol

def main():
    out_dir = "./agent_one_artifacts"
    os.makedirs(out_dir, exist_ok=True)

    bert_name = "bert-base-uncased"
    max_length = 160
    batch_size = 32
    epochs = 3
    lr = 2e-4
    test_size = 0.2
    seed = 42
    freeze_bert = True   # set False to fine-tune

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = BertTokenizer.from_pretrained(bert_name)

    texts, y, tcol, lcol = load_from_training_folder("./training_data")

    X_train, X_test, y_train, y_test = train_test_split(
        texts, y, test_size=test_size, random_state=seed, stratify=y
    )

    train_ds = TextLabelDataset(X_train, y_train, tokenizer, max_length)
    test_ds  = TextLabelDataset(X_test,  y_test,  tokenizer, max_length)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=2)

    model = AgentOneBertBinary(bert_name=bert_name, freeze_bert=freeze_bert).to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)

    best_f1 = 0.0
    last_report = {}
    golds, preds, probs = [], [], []

    for epoch in range(1, epochs + 1):
        # Train
        model.train()
        total_loss = 0.0
        for input_ids, attention, labels in train_loader:
            input_ids = input_ids.to(device)
            attention = attention.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(input_ids, attention).squeeze(1)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_train = total_loss / max(1, len(train_loader))

        # Eval
        model.eval()
        golds, preds, probs = [], [], []
        with torch.no_grad():
            for input_ids, attention, labels in test_loader:
                input_ids = input_ids.to(device); attention = attention.to(device)
                p = model(input_ids, attention).squeeze(1).detach().cpu().numpy()
                probs.extend(p.tolist())
                golds.extend(labels.numpy().tolist())
        pred_arr = (np.array(probs) > 0.5).astype(int)
        preds = pred_arr.tolist()

        acc = accuracy_score(golds, preds)
        f1 = f1_score(golds, preds)
        try:
            auc = roc_auc_score(golds, probs)
        except Exception:
            auc = float("nan")

        print(f"Epoch {epoch}/{epochs} | train_loss={avg_train:.4f} | acc={acc:.4f} | f1={f1:.4f} | auc={auc:.4f}")

        # classification report (per epoch)
        last_report = classification_report(golds, preds, target_names=["legitimate", "phishing"], output_dict=True)

        # checkpoint by F1
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), os.path.join(out_dir, "agent_one_bert_binary.pt"))
            with open(os.path.join(out_dir, "tokenizer.json"), "w") as f:
                json.dump({"bert_name": bert_name, "max_length": max_length, "text_col": tcol, "label_col": lcol}, f)

    # final metrics
    metrics = {"best_f1": float(best_f1), "accuracy": float(acc), "auc": float(auc)}
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(last_report, f, indent=2)

    print("Saved artifacts to ./agent_one_artifacts")

if __name__ == "__main__":
    main()
