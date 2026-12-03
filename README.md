<div align="center">

# 中文新闻标题分类


<br>

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white) 
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white) 
![Transformers](https://img.shields.io/badge/Transformers-4.45.2-yellow) 
![SwanLab](https://img.shields.io/badge/SwanLab-0.10.2-6A5ACD) 
![Test Acc](https://img.shields.io/badge/Test%20Acc-83.08%25-brightgreen) 
![Macro-F1](https://img.shields.io/badge/Macro--F1-81.98%25-blue)

<br>

[1. 项目概览](#1-项目概览) · [2. 数据集](#2-数据集) · [3. 方法](#3-方法) · [4. 实验设计](#4-实验设计) · [5. 结果](#5-结果) 
</div>

---

## 1. 项目概览

### 1.1 主要结果

| 项目                | 结果                                                                     |
| ----------------- | ---------------------------------------------------------------------- |
| 交付配置              | `lr = 2e-5` · `batch_size = 16` · `dropout = 0.1` · `max_length = 128` |
| **Test Accuracy** | **83.08% ± 0.28%**（3 seeds: 42 / 66 / 99）                              |
| **Test Macro-F1** | **81.98% ± 0.15%**                                                     |
| 训练成本              | 单 seed 约 2–4 min|
| 记录方式              | SwanLab 全程记录|

### 1.2 主要工作

- **单变量消融**：Dropout（0.1 / 0.2 / 0.3 / 0.4）→ 学习率（1e-5 / 2e-5 / 3e-5）→ Batch Size（8 / 16），每次只动一个参数，其余锁定。
- **多种子重复**：每组 3 个种子，取 `mean ± std` 。  
---

## 1.3. 项目结构 

```text
nlp-demo1/
├── configs/
│   └── params.json          # 超参数配置
├── config.py                # 读取 params.json，定义路径与设备
├── data.py                  # read_data / TextDataset / collate_fn
├── model.py                 # BERT + Dropout + Linear 分类头
├── trainer.py               # 单 seed 训练、验证、早停、保存、测试
├── utils.py                 # set_seed / evaluate
├── main.py                  # 主入口，统筹 3 个种子
├── requirements.txt
```

## 1.4. 运行

```bash
pip install -r requirements.txt
python main.py
```

依赖版本见 `requirements.txt`；一次运行依次训练 `[42, 66, 99]` 三个种子，结束后打印 `mean ± std` 汇总。

完整参数见 `configs/params.json`：

```json
{
  "model_name": "bert-base-chinese",
  "max_length": 128,
  "batch_size": 16,
  "lr": 2e-5,
  "max_epochs": 10,
  "patience": 3,
  "seed_list": [42, 66, 99],
  "dropout": 0.1,
  "max_norm": 1.0,
  "warmup_ratio": 0.1
}
```
> **复现消融实验**：只需修改 `configs/params.json` 中的对应字段（如 `dropout` 改为 `0.2`，或 `lr` 改为 `1e-5`），再次运行 `python main.py` 即可。
>
> **产物保存**：每次运行会自动生成带时间戳的独立文件夹（`outputs/exp_YYYYMMDD_HHMMSS/`），模型权重与 SwanLab 本地日志均保存在内，互不覆盖。


## 2. 数据集

### 2.1 基本情况

来源为今日头条文本分类数据集（TNEWS）切片。每行 5 个字段、以 `_!_` 分隔，第 2 字段为类别 `code`，第 4 字段为新闻标题。**模型只使用标题**，共 15 个类别（标签 `100–116`，实际缺少 `105`、`111`）。

| 划分  | 文件             |  样本数 |
| --- | -------------- | ---: |
| 训练集 | `train_3k.txt` | 3000 |
| 验证集 | `dev_1k.txt`   | 1000 |
| 测试集 | `test_1k.txt`  | 1064 |

## 3. 方法

### 3.1 模型

```python
# 1. BERT 主干提取 [CLS] 句向量特征
outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
pooled = outputs.pooler_output   # 形状: [B, hidden_size]

# 2. 动态获取特征维度，过 Dropout 后进行分类映射
hidden_size = self.bert.config.hidden_size
logits = self.classifier(self.dropout(pooled))   # 形状: [B, num_labels]

# 3. 计算交叉熵损失
loss = self.loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
```

- 取 **`pooler_output`**（`[CLS]` 经 `Linear + Tanh` 后的句子级向量），而非对所有 token 做 mean pooling。标题短、关键信息集中，`[CLS]` 在预训练阶段已被训练为聚合句义；实现上也不必处理 padding mask 的加权平均。
- 分类头是一层线性层。

### 3.2 训练配方

| 组件         | 设置                                                                  | 说明                                                                            |
| ---------- | ------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| 优化器        | AdamW（`lr = 2e-5`，`weight_decay = 0.01`，`betas = (0.9, 0.999)`，`eps = 1e-8`） | 代码只显式传 `lr`，其余均为 PyTorch 默认值。
| 学习率        | `2e-5`                                                              |  |
| 学习率调度      | Linear warmup (10%) + linear decay                                  |避免初期大梯度破坏预训练权重 |
| 梯度裁剪       | `max_norm = 1.0`                                                    | 每个 batch 在 `optimizer.step()` 前按全局范数裁剪，进行缩放，抑制梯度爆炸                        |
| Dropout    | 0.1（分类头前）                                                           | 用于正则                                   |
| Batch size | 16（train / dev / test 一致）                                            |
| 最大轮数       | 10                                                                  | 21 个消融 run 实际跑 5–10 轮     |
| 早停         | `patience = 3`                                                      | 监控 dev Acc，连续 3 轮未超过历史最优即停止                                                  |
| 模型选择       | dev Acc 最高的 checkpoint                                              | 只在严格提升时覆盖保存，并列时保留更早 epoch；测试集不参与 run 内选择                                      |
| 随机种子       | 42 / 66 / 99                                                        | `set_seed` 同时固定 random / torch / CUDA |
| 序列长度       | `max_length = 128`（截断上限），`padding="longest"`                    | 按 batch 内最长样本动态补齐 |
| 损失函数       | CrossEntropyLoss                                                    | 单标签 15 分类                                     |

## 4. 实验设计

### 4.1 研究问题

| 编号  | 问题                        | 对应实验 |
| --- | ------------------------- | ---- |
| RQ1 | Dropout大小对实验的影响 | G1   |
| RQ2 | 学习率大小对实验的影响| G2   |
| RQ3 | Batch size 大小对实验的影响| G3   |

### 4.2 固定参数

```json
{
  "model_name": "bert-base-chinese",
  "max_length": 128,
  "max_epochs": 10,
  "patience": 3,
  "seed_list": [42, 66, 99],
  "max_norm": 1.0,
  "warmup_ratio": 0.1
}
```

### 4.3 实验矩阵：

| 组  | 维度         | 取值                | 锚点                |   runs |
| -- | ---------- | ----------------- | ----------------- | -----: |
| G0 | 初始基线       | `2e-5 / 16 / 0.2` | —                 |      3 |
| G1 | Dropout    | `0.1 / 0.3 / 0.4` | `2e-5 / 16 / 0.2` |      9 |
| G2 | 学习率        | `1e-5 / 3e-5`     | `2e-5 / 16 / 0.1` |      6 |
| G3 | Batch size | `8`               | `2e-5 / 16 / 0.1` |      3 |
|    |            |                   | **合计**            | **21** |

先固定 `lr=2e-5, bs=16` 扫 dropout（G1），确定 0.1 为最优后，再以 `2e-5 / 16 / 0.1` 为锚点扫学习率（G2）与 batch size（G3）。

两个未纳入的点：

- **`bs=32`**
- **`lr=4e-5`**：3e-5 已出现明显震荡，继续加大只会放大不稳定。

## 5. 结果

6 张曲线图取自 SwanLab 的原始记录。横轴为全局 step，bs=16 时 1 epoch 约 188 步，bs=8 时为 375 步。

### 5.1 主结果

|  #  |    lr    |   bs   | dropout |   Test Acc (%)   | Test Macro-F1 (%) | ΔAcc vs 1 |             说明            |
| :-: | :------: | :----: | :-----: | :--------------: | :---------------: | :-------: | :-----------------------: |
|  1  | **2e-5** | **16** | **0.1** | **83.08 ± 0.28** |  **81.98 ± 0.15** |     —     | Acc 与 F1 双高，两项标准差最小    |
|  2  |   2e-5   |   16   |   0.2   |   83.05 ± 0.35   |    81.50 ± 0.24   |   −0.03   | Acc 与配置 1 持平，F1 低 0.48 pp |
|  3  |   2e-5   |   16   |   0.3   |   82.71 ± 0.41   |    80.07 ± 2.33   |   −0.37   | F1 标准差太高    |
|  4  |   2e-5   |   16   |   0.4   |   82.58 ± 0.35   |    79.93 ± 2.14   |   −0.50   | Macro-F1下跌80  |
|  5  |   1e-5   |   16   |   0.1   |   83.08 ± 0.28   |    81.61 ± 0.36   |    0.00   | Acc 并列，F1 低 0.37，收敛较慢   |
|  6  |   3e-5   |   16   |   0.1   |   81.77 ± 1.54   |    80.05 ± 2.17   |   −1.31   | 种子间波动大，标准差较高  |
|  7  |   2e-5   |    8   |   0.1   |   82.96 ± 0.70   |    81.28 ± 0.69   |   −0.12   | 标准差较高  |

配置 1 的 Test Acc 为 83.08%；Macro-F1 与两项标准差同时最优，确定为交付配置。配置 1、2、5 的 Acc 差异不超过 0.03 pp，在测试集上不可区分，选型依据落在 Macro-F1 与标准差上。

同一批 run 的 micro 指标，单标签多分类下 micro-P = micro-R = micro-F1 = Acc

| 序号 | 配置 (lr / bs / dp) | Test Micro-P/R/F1（%） |
| ---- | ------------------- | ---------------------- |
| 1    | 2e-5 / 16 / 0.1     | 83.08 ± 0.28           |
| 2    | 2e-5 / 16 / 0.2     | 83.05 ± 0.35           |
| 3    | 2e-5 / 16 / 0.3     | 82.71 ± 0.41           |
| 4    | 2e-5 / 16 / 0.4     | 82.58 ± 0.35           |
| 5    | 1e-5 / 16 / 0.1     | 83.08 ± 0.28           |
| 6    | 3e-5 / 16 / 0.1     | 81.77 ± 1.54           |
| 7    | 2e-5 / 8 / 0.1      | 82.96 ± 0.70           |

### 5.2 消融结果

三组消融按 dropout、学习率、batch size 的顺序展开，每组先给 3 种子均值，再配该组的曲线，最后给出结论。单条轨迹只用于展示形态，配置排序以 3 种子均值为准。

#### 5.2.1 Dropout

| dropout |  Acc  | Macro-F1 |  F1 std  | 末轮 train loss | 最优 epoch |
| :-----: | :---: | :------: | :------: | :-----------: | :------: |
|   0.1   | 83.08 |   81.98  |   0.15   |     0.029     |    6.7   |
|   0.2   | 83.05 |   81.50  |   0.24   |     0.038     |    5.7   |
|   0.3   | 82.71 |   80.07  | **2.33** |     0.046     |    5.7   |
|   0.4   | 82.58 |   79.93  | **2.14** |     0.071     |    4.0   |

图 1、图 2 为 dropout 组的 4 条轨迹：seed 42 的 dp=0.1 / 0.2 / 0.3 与 seed 66 的 dp=0.2。
<img width="992" height="462" alt="屏幕截图 2026-11-05 174905" src="https://github.com/user-attachments/assets/a85978dd-1188-44cc-89b6-7122f8701849" />
图 1：SwanLab 看板截图，dropout 组 4 个 run 的对比。上排依次为 train loss、train loss、dev loss；下排为 dev Acc、Macro-P、Macro-R。
<img width="995" height="460" alt="屏幕截图 2026-11-05 174915" src="https://github.com/user-attachments/assets/d828c760-76e3-4846-a447-7dbf09717923" />
图 2：同一批 run 的 Macro-F1 与三个 micro 指标。

- **Dropout的影响**：`dropout=0.3` 时 F1 标准差增至 2.33，Acc 维持在 82.71% 的正常水平，但 Macro-F1 下降至 80.01%。说明强正则化并没有影响模型对多数大类的识别，而是破坏了长尾少数类的特征。
  
**结论**：`dropout=0.1`。在 Acc 等价的前提下，它提供了最高的 F1 得分与极小的方差，是小数据集微调的最佳平衡点。

#### 5.2.2 学习率

|    lr    |    Acc    |  Acc std |  Macro-F1 | 第 1 轮 dev Acc | 末轮 train loss | 三个种子的最优 epoch |
| :------: | :-------: | :------: | :-------: | :-----------: | :-----------: | ------------- |
|   1e-5   |   83.08   |   0.28   |   81.61   |   **73.3%**   |     0.100     | 7 / 5 / 4     |
| **2e-5** | **83.08** | **0.28** | **81.98** |     78.9%     |     0.029     | 7 / 9 / 4     |
|   3e-5   |   81.77   | **1.54** |   80.05   |     79.3%     |     0.046     | **2 / 5 / 8** |

<img width="989" height="460" alt="屏幕截图 2026-11-05 175216" src="https://github.com/user-attachments/assets/d51c4ce5-c409-4dc5-a51c-4b55a3adc0f6" />

图 3：学习率对照组（1e-5 / 2e-5 / 3e-5，bs=16、dp=0.1）。上排依次为 train loss、 train loss、dev loss；下排为 dev Acc、Macro-P、Macro-R。

<img width="983" height="465" alt="屏幕截图 2026-11-05 175201" src="https://github.com/user-attachments/assets/0d3ab0f0-138e-409e-81c3-4fd0acd4bd12" />

图 4：同一组 run 的 Macro-F1 与三个 micro 指标。micro-P / micro-R / micro-F1 

- **收敛速度的差异**：学习率主要影响前期收敛快慢。`1e-5` 首轮 Dev Acc 仅 73.3%，虽然最终 Acc较高，但整体收敛进度滞后，且 Macro-F1 略低（81.61）。
**结论**：`lr=2e-5`。它是兼顾快速收敛与稳定泛化的最优平衡点。
  
#### 5.2.3 Batch size

|   bs   | 步/epoch |  Test Acc |  Acc std | Test Macro-F1 |   dev 均值  |    ΔAcc    | 最优轮 dev loss |
| :----: | :-----: | :-------: | :------: | :-----------: | :-------: | :--------: | :---------: |
| **16** |   188   | **83.08** | **0.28** |   **81.98**   |   83.17   |    −0.09   |    0.949    |
|    8   |   375   |   82.96   |   0.70   |     81.28     | **83.53** |  **−0.57** |  **1.135**  |

<img width="995" height="462" alt="屏幕截图 2026-11-05 175238" src="https://github.com/user-attachments/assets/0ef7f5f7-8321-452e-a815-1725d1860b80" />

图 5：bs=8 与 bs=16 的对照（同为 2e-5、dp=0.1、seed 42）。上排依次为 train loss、train loss、dev loss；下排为 dev Acc、Macro-P、Macro-R。

<img width="996" height="459" alt="屏幕截图 2026-11-05 175246" src="https://github.com/user-attachments/assets/ea4940f9-57f0-4145-a96c-ffc1f7fe5b1f" />

图 6：同一组 run 的 Macro-F1 与三个 micro 指标。

- **过拟合出现更早、更剧烈**： `bs=8` 更早到达验证损失最低点，早于`bs=16`；随后验证损失快速抬升，在最优验证点上，`bs=8` 的验证损失为 1.135，相比`bs=16`的 0.949 提升 20%，表明小批次下模型泛化能力显著下降。

**结论**：减小 batch size 没有提升模型精度上限，反而引入更大的梯度方差，更早触发过拟合。

### 5.3 逐次运行明细（21 runs）

<details>

<summary>点击展开：每个 run 的轮数、最优 epoch、dev 指标与末轮 loss</summary>

| 配置 (lr/bs/dp) | seed | 实际轮数 | 最优 epoch | Dev Acc (%) | Dev Macro-F1 (%) | 末轮 train loss | 末轮 dev loss |
| :-------------: | :--: | :------: | :--------: | :---------: | :--------------: | :-------------: | :-----------: |
|   2e-5/16/0.1   |  42  |    10    |     7      |    83.20    |      81.96       |      0.014      |     0.952     |
|   2e-5/16/0.1   |  66  |    10    |     9      |    83.20    |      82.06       |      0.019      |     0.958     |
|   2e-5/16/0.1   |  99  |    7     |     4      |    83.10    |      81.28       |      0.053      |     0.937     |
|   2e-5/16/0.2   |  42  |    9     |     6      |    82.90    |      81.62       |      0.033      |     0.951     |
|   2e-5/16/0.2   |  66  |    10    |     7      |    83.20    |      82.24       |      0.024      |     0.984     |
|   2e-5/16/0.2   |  99  |    7     |     4      |    82.70    |      81.32       |      0.059      |     0.983     |
|   2e-5/16/0.3   |  42  |    10    |     7      |    82.50    |      81.12       |      0.019      |     0.979     |
|   2e-5/16/0.3   |  66  |    10    |     7      |    83.60    |      82.38       |      0.022      |     0.978     |
|   2e-5/16/0.3   |  99  |    6     |     3      |    82.50    |    **76.54**     |      0.096      |     0.885     |
|   2e-5/16/0.4   |  42  |    6     |     3      |    83.00    |    **76.40**     |      0.099      |     0.870     |
|   2e-5/16/0.4   |  66  |    8     |     5      |    83.20    |      81.80       |      0.051      |     0.922     |
|   2e-5/16/0.4   |  99  |    7     |     4      |    83.10    |      81.45       |      0.062      |     0.936     |
|   1e-5/16/0.1   |  42  |    10    |     7      |    83.10    |      81.94       |      0.067      |     0.842     |
|   1e-5/16/0.1   |  66  |    8     |     5      |    83.20    |      81.27       |      0.101      |     0.808     |
|   1e-5/16/0.1   |  99  |    7     |     4      |    83.30    |      81.19       |      0.132      |     0.752     |
|   3e-5/16/0.1   |  42  |    5     |     2      |    82.10    |      79.54       |      0.117      |     0.946     |
|   3e-5/16/0.1   |  66  |    8     |     5      |    83.60    |      82.08       |      0.015      |     1.015     |
|   3e-5/16/0.1   |  99  |    10    |     8      |    83.20    |      81.80       |      0.005      |     1.019     |
|   2e-5/8/0.1    |  42  |    8     |     5      |    83.60    |      82.50       |      0.030      |     1.185     |
|   2e-5/8/0.1    |  66  |    9     |     6      |    83.80    |      82.74       |      0.011      |     1.157     |
|   2e-5/8/0.1    |  99  |    8     |     5      |    83.20    |      81.45       |      0.031      |     1.063     |

说明：`最优 epoch` 为 dev Acc 首次达到该 run 最大值的轮次（对应代码中 `dev_acc > best_dev_acc` 的保存点）；`实际轮数 < 10` 表示触发 `patience=3` 早停。

</details>

---



