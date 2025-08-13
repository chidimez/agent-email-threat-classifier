#!/usr/bin/env python3

import json
import torch
from transformers import BertTokenizer, BertModel
import torch.nn as nn

from agent_one_inference import set_model, analyze_email

class AgentOneBertBinary(nn.Module):
    def __init__(self, bert_name: str = "bert-base-uncased"):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_name)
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
        cls = out.last_hidden_state[:, 0, :]
        return self.classifier(cls)

# Load artifacts from local folder
ART_DIR = "./agent_one_artifacts"
cfg = json.load(open(f"{ART_DIR}/tokenizer.json"))
bert_name = cfg.get("bert_name", "bert-base-uncased")

state = torch.load(f"{ART_DIR}/agent_one_bert_binary.pt", map_location="cpu")
model = AgentOneBertBinary(bert_name=bert_name)
model.load_state_dict(state, strict=False)
set_model(model)

# Example email payload (replace with your DB row)
email = {
    "subject": "Password reset required",
    "body_plain": "Your account will be suspended. Verify your password now at https://update-account.click",
    "headers_json": {
        "From": "Security <no-reply@update-account.click>",
        "Reply-To": "help@update-account.click",
        "SPF": "fail",
        "DKIM": "fail",
        "DMARC": "fail",
        "Subject": "Password reset required",
        "Date": "Mon, 22 Jul 2025 23:45:00 +0000"
    },
    "links_json": ["https://update-account.click"],
    "has_attachments": False,
    "sender_address": "no-reply@update-account.click",
    "raw_date": "Mon, 22 Jul 2025 23:45:00 +0000",
    "to_addresses": "user@company.com",
}

print(json.dumps(analyze_email(email), indent=2))
