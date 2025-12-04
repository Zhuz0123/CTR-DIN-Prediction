# 🔥 CTR-DIN-Prediction 点击率预估系统（Wide&Deep → DeepFM → DIN）

📌 作者：**Zhuz0123**  
📧 邮箱：**953153859@qq.com**

本项目为端到端 CTR（Click-Through Rate）点击率预估系统，完整复现工业界模型演进链路：

Wide&Deep → DeepFM → DIN（Deep Interest Network）


模型逐步增强 **稀疏特征交叉能力 → 用户行为序列建模能力 → 注意力激活兴趣强度**，最终实现 AUC 从 **0.6759 → 0.7676 → 0.8347** 的显著提升。

---

## 📌 项目特点

✔ 端到端 CTR 预测系统  
✔ 支持 **Wide&Deep、DeepFM、DIN** 逐层演进  
✔ 自动构建用户行为序列（C2 → user_id，C3 → item_id）  
✔ DIN 注意力激活用户兴趣（Activation Unit）  
✔ 模型效果显著提升，数值稳定可复现

---

## 📊 模型效果对比（相同数据与训练配置）

| 模型 | AUC | LogLoss | 相对提升 |
|------|------|---------|----------|
| Wide&Deep | 0.6759 | 0.6874 | — |
| DeepFM | 0.7676 | 0.4745 | **+0.0917 vs Wide&Deep** |
| ⭐ DIN（本项目最佳） | ⭐ 0.8347 | ⭐ 0.4138 | ⭐ **+0.0671 vs DeepFM** / **+0.1588 vs Wide&Deep** |

📌 **DIN 通过用户行为序列建模 + 注意力机制提供了最优性能，是本项目核心亮点。**

---

## 📂 项目结构

```text
CTR-DIN-Prediction/
│
├── data/
│   ├── raw/                     # 原始数据（未上传）
│   └── processed/               # 特征工程输出（未上传）
│
├── src/
│   ├── convert_criteo_raw.py    # 将无表头 tsv 转为标准 Criteo 列名
│   ├── feature_engineering.py   # 特征工程（归一化、编码）
│   ├── dataset.py               # CriteoDataset / CriteoDinDataset
│   ├── metrics.py               # AUC / LogLoss
│   ├── train.py                 # 训练 Wide&Deep / DeepFM
│   ├── train_din.py             # 训练 DIN
│   │
│   ├── layers/
│   │   ├── fm.py                # FM 二阶特征交叉
│   │   └── attention.py         # DIN 注意力机制
│   │
│   └── models/
│       ├── wide_deep.py         # Wide&Deep
│       ├── deepfm.py            # DeepFM
│       └── din.py               # DIN
│
├── experiments/                 # 保存模型权重（未上传）
├── assets/                      # 可选：流程图 / 模型结构图 / 曲线图
└── README.md

```


---

## 🚀 训练方式

### Wide&Deep 基线模型
```bash
python src/train.py \
  --model wide_deep \
  --batch_size 2048 \
  --epochs 3

DeepFM（特征交叉增强）

python src/train.py \
  --model deepfm \
  --batch_size 2048 \
  --epochs 3 \
  --lr 5e-4

⭐ DIN（行为序列建模 + 注意力机制）

python src/train_din.py \
  --batch_size 256 \
  --epochs 3 \
  --max_hist_len 20 \
  --lr 3e-4

🧠 技术亮点
技术点	本项目实现方式
稀疏特征高基数问题	单一大 Embedding 表 + offsets 映射
行为序列构造	C2 作为 user_id，C3 作为 item_id
负样本抑制	仅将 label==1 的行为加入历史序列
DIN 注意力机制	[k, q, k-q, k*q] 拼接 + MLP 激活强度
数值稳定性	-1e9 Mask 避免 softmax 溢出；BCEWithLogitsLoss 替代 BCELoss
模型演进	Wide&Deep → DeepFM → DIN，实验验证增益闭环
📦 环境依赖

Python 3.10
PyTorch ≥ 1.13
numpy
pandas
scikit-learn
tqdm

安装方式：

pip install -r requirements.txt

📧 联系方式

作者：Zhuz0123
邮箱：953153859@qq.com
岗位意向：搜索 / 推荐 / 广告算法工程师
欢迎交流推荐系统建模与 CTR 工程实践！

⭐ 如果这个项目对你有帮助，欢迎 Star 支持本仓库，让更多同学看到 🙌