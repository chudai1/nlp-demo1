import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer

def read_data(path):
    data_list = []
    unique_codes = set()

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            part_data = line.split("_!_")
            if len(part_data) == 5:
                unique_codes.add(part_data[1])

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            part_data = line.split("_!_")
            if len(part_data) == 5:
                data_list.append({"text": part_data[3], "code": part_data[1]})

    return data_list, unique_codes


def prepare_data(train_path, dev_path, test_path):

    train_raw, train_codes = read_data(train_path)
    dev_raw, dev_codes = read_data(dev_path)
    test_raw, test_codes = read_data(test_path)

    all_codes = train_codes.union(dev_codes).union(test_codes)
    label_map = {code: idx for idx, code in enumerate(sorted(list(all_codes)))}

    for rows in (train_raw, dev_raw, test_raw):
        for item in rows:
            item["label"] = label_map[item["code"]]

    return train_raw, dev_raw, test_raw, label_map


class TextDataset(Dataset):
    
    def __init__(self, data_list, tokenizer=None, max_length=128):
        self.texts = [item["text"] for item in data_list]
        self.labels = [item["label"] for item in data_list]
        self.tokenizer = tokenizer if tokenizer is not None else BertTokenizer.from_pretrained("bert-base-chinese")
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return {
            "text": self.texts[idx],
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }

    def collate_fn(self, batch):
        texts = [item["text"] for item in batch]
        labels = torch.stack([item["labels"] for item in batch])
        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding="longest",
            max_length=self.max_length,
            return_tensors="pt",
        )
        encodings["labels"] = labels
        return encodings

    def get_data_loader(self, batch_size=16, shuffle=True, **kwargs):
        return DataLoader(
            self,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=self.collate_fn,
            **kwargs,
        )
