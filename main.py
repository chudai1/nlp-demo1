import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import numpy as np
import swanlab
from transformers import AutoTokenizer
from config import Config, params_path
from data import prepare_data, TextDataset
from trainer import Trainer
from utils import set_seed

if __name__ == "__main__":
    cfg = Config.from_json(params_path)

    print(f"当前设备：{cfg.device}")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)

    train_raw, dev_raw, test_raw, label_map = prepare_data(cfg.train_path, cfg.dev_path, cfg.test_path)
    num_classes = len(label_map)

    print(f"训练集: {len(train_raw)} | 验证集: {len(dev_raw)} | 测试集: {len(test_raw)}")
    print(f"自动检测到 {num_classes} 个类别。")

    train_set = TextDataset(train_raw, tokenizer, cfg.max_length)
    dev_set = TextDataset(dev_raw, tokenizer, cfg.max_length)
    test_set = TextDataset(test_raw, tokenizer, cfg.max_length)

    dev_loader = dev_set.get_data_loader(batch_size=cfg.batch_size, shuffle=False)
    test_loader = test_set.get_data_loader(batch_size=cfg.batch_size, shuffle=False)

    all_metrics = {k: [] for k in ["acc", "macro_p", "macro_r", "macro_f1", "micro_p", "micro_r", "micro_f1"]}

    for run_idx, seed in enumerate(cfg.seed_list):
        print(f"\n===== 第 {run_idx+1} 轮，seed = {seed} =====")
        set_seed(seed)
        train_loader = train_set.get_data_loader(batch_size=cfg.batch_size, shuffle=True)

        swanlab.init(
            project="tnews_classification",
            experiment_name=f"seed{seed}_lr{cfg.lr}_bs{cfg.batch_size}",
            config={"lr": cfg.lr, "batch_size": cfg.batch_size, "dropout": cfg.dropout, "run_name": cfg.run_name},
            reinit=True,
            mode="offline",
        )

        trainer = Trainer(cfg, seed, train_loader, dev_loader, test_loader, num_classes)
        test_metrics = trainer.run()
        for key in all_metrics:
            all_metrics[key].append(test_metrics[key])

    print("\n" + "=" * 20 + " 全部种子实验最终汇总结果 " + "=" * 20)

    def print_metric(name, key):
        if not all_metrics[key]:
            return
        arr = np.array(all_metrics[key])
        print(f"{name:<20} {arr.mean()*100:.2f}% ± {arr.std()*100:.2f}%")

    print_metric("平均 Test Acc:", "acc")
    print("-" * 50)
    print_metric("平均 Test Macro-F1:", "macro_f1")
    print_metric("平均 Test Micro-F1:", "micro_f1")
    print("=" * 60 + "\n")

    swanlab.finish()
