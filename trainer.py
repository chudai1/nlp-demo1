import json
import os
import torch
from tqdm import tqdm
import swanlab
from transformers import get_cosine_schedule_with_warmup
from utils import evaluate
from model import TextClassifier

class Trainer:
    def __init__(self, config, seed, train_loader, dev_loader, test_loader, num_classes):
        self.config = config
        self.seed = seed
        self.train_loader = train_loader
        self.dev_loader = dev_loader
        self.test_loader = test_loader
        self.num_classes = num_classes
        self.device = config.device

        self.model = TextClassifier(
            model_name=config.model_name,
            num_labels=num_classes,
            dropout=config.dropout,
        ).to(self.device)

        self.optimizer = torch.optim.AdamW([
            {"params": self.model.bert.parameters(), "lr": config.lr},
            {"params": self.model.classifier.parameters(), "lr": config.head_lr},
        ])

        total_steps = len(train_loader) * config.max_epochs
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=int(config.warmup_ratio * total_steps),
            num_training_steps=total_steps,
        )

        self.best_dev_acc = -1.0
        self.best_epoch = 0
        self.best_model_path = os.path.join(config.output_dir, f"best_bert_seed{seed}.pth")
        self.history = {"train_loss": [], "dev_loss": [], "dev_acc": [], "dev_macro_f1": []}

    def train_epoch(self, epoch):
        self.model.train()
        sum_loss = 0.0
        total_samples = 0
        progress = tqdm(self.train_loader, desc=f"seed{self.seed} TRAIN {epoch+1}")

        for step, batch in enumerate(progress):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)

            self.optimizer.zero_grad()
            output = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = output["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.config.max_norm)
            self.optimizer.step()
            self.scheduler.step()

            sum_loss += loss.item() * labels.size(0)
            total_samples += labels.size(0)
            progress.set_postfix({"loss": f"{loss.item():.4f}"})

            if step % 10 == 0:
                swanlab.log({"train_loss_step": loss.item()}, step=epoch * len(self.train_loader) + step)

        return sum_loss / total_samples

    def evaluate(self, loader):
        return evaluate(self.model, loader, self.device, self.num_classes)

    def train(self):
        no_improve = 0

        for epoch in range(self.config.max_epochs):
            avg_train_loss = self.train_epoch(epoch)
            dev_metrics = self.evaluate(self.dev_loader)

            print(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Dev Acc: {dev_metrics['acc']*100:.2f}% | Dev Macro-F1: {dev_metrics['macro_f1']*100:.2f}%")

            swanlab.log({
                "epoch_train_loss": avg_train_loss,
                "epoch_dev_loss": dev_metrics['loss'],
                "epoch_dev_acc": dev_metrics['acc'],
                "epoch_dev_macro_p": dev_metrics['macro_p'],
                "epoch_dev_macro_r": dev_metrics['macro_r'],
                "epoch_dev_macro_f1": dev_metrics['macro_f1'],
                "epoch_dev_micro_p": dev_metrics['micro_p'],
                "epoch_dev_micro_r": dev_metrics['micro_r'],
                "epoch_dev_micro_f1": dev_metrics['micro_f1'],
                "learning_rate": self.scheduler.get_last_lr()[0],
            })

            self.history["train_loss"].append(avg_train_loss)
            self.history["dev_loss"].append(dev_metrics["loss"])
            self.history["dev_acc"].append(dev_metrics["acc"])
            self.history["dev_macro_f1"].append(dev_metrics["macro_f1"])

            if dev_metrics['acc'] > self.best_dev_acc:
                self.best_dev_acc = dev_metrics['acc']
                self.best_epoch = epoch + 1
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'best_acc': self.best_dev_acc,
                }, self.best_model_path)
                print(f"seed{self.seed} 表现更好，保存 checkpoint (Acc: {self.best_dev_acc*100:.2f}%)")
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.config.patience:
                    print(f"seed {self.seed} 触发早停！")
                    break

        with open(os.path.join(self.config.output_dir, f"history_seed{self.seed}.json"), "w", encoding="utf-8") as f:
            json.dump(self.history, f, ensure_ascii=False, indent=2)

    def test(self):
        print("\n== 训练结束，加载最优权重做测试 ==")

        checkpoint = torch.load(self.best_model_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        test_metrics = self.evaluate(self.test_loader)
        print(f"seed {self.seed} 测试集 -> Acc: {test_metrics['acc']*100:.2f}% | Macro-F1: {test_metrics['macro_f1']*100:.2f}% | Micro-F1: {test_metrics['micro_f1']*100:.2f}%")

        result = {
            "best_epoch": self.best_epoch,
            "best_dev_acc": self.best_dev_acc,
            **test_metrics,
        }
        with open(os.path.join(self.config.output_dir, f"result_seed{self.seed}.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        return test_metrics

    def run(self):
        self.train()
        return self.test()
