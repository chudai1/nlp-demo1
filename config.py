import os
import json
import torch
from datetime import datetime

base_dir = os.path.dirname(os.path.abspath(__file__))
params_path = os.path.join(base_dir, "configs", "params.json")


class Config:
    def __init__(self, params):
        self.model_name = params["model_name"]
        self.max_length = params["max_length"]
        self.batch_size = params["batch_size"]
        self.lr = params["lr"]
        self.max_epochs = params["max_epochs"]
        self.patience = params["patience"]
        self.seed_list = params["seed_list"]
        self.dropout = params["dropout"]
        self.max_norm = params["max_norm"]
        self.warmup_ratio = params["warmup_ratio"]
        self.head_lr = params["head_lr"]

        self.train_path = os.path.join(base_dir, "..", "train_3k.txt")
        self.dev_path = os.path.join(base_dir, "..", "dev_1k.txt")
        self.test_path = os.path.join(base_dir, "..", "test_1k.txt")

        self.run_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_lr{self.lr}_bs{self.batch_size}_dp{self.dropout}"
        self.output_dir = os.path.join(base_dir, "outputs", self.run_name)
        os.makedirs(self.output_dir, exist_ok=True)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @classmethod
    def from_json(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f))
