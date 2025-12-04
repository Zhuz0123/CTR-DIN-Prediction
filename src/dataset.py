import pandas as pd
import torch
from torch.utils.data import Dataset


class CriteoDataset(Dataset):
    def __init__(self, csv_path: str):
        super().__init__()
        self.df = pd.read_csv(csv_path)

        # label 列
        if "label" in self.df.columns:
            self.label_col = "label"
        else:
            self.label_col = self.df.columns[0]
            self.df.rename(columns={self.label_col: "label"}, inplace=True)
            self.label_col = "label"

        # 稀疏/连续特征列
        self.sparse_cols = [c for c in self.df.columns if c.startswith("C")]
        self.dense_cols = [c for c in self.df.columns if c.startswith("I")]

        # 计算每个离散特征的 vocab_size
        self.field_dims = [int(self.df[c].max()) + 1 for c in self.sparse_cols]

        self.labels = self.df[self.label_col].values.astype("float32")
        self.sparse_values = self.df[self.sparse_cols].values.astype("int64")
        self.dense_values = self.df[self.dense_cols].values.astype("float32")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        label = self.labels[idx]
        x_sparse = self.sparse_values[idx]
        x_dense = self.dense_values[idx]

        return (
            torch.from_numpy(x_sparse),
            torch.from_numpy(x_dense),
            torch.tensor(label, dtype=torch.float32),
        )

from collections import defaultdict


class CriteoDinDataset(Dataset):
    """
    用于 DIN 的 Dataset：
    - user_id 使用 C2
    - item_id 使用 C3
    - 构造每个样本的历史点击 item 序列（同一用户，之前 label==1 的 C3）
    """

    def __init__(self, csv_path: str, user_col="C2", item_col="C3", max_hist_len: int = 20):
        super().__init__()
        self.df = pd.read_csv(csv_path)

        self.user_col = user_col
        self.item_col = item_col
        self.max_hist_len = max_hist_len

        # label 列
        if "label" in self.df.columns:
            self.label_col = "label"
        else:
            self.label_col = self.df.columns[0]
            self.df.rename(columns={self.label_col: "label"}, inplace=True)
            self.label_col = "label"

        # 稀疏/连续特征列
        self.sparse_cols = [c for c in self.df.columns if c.startswith("C")]
        self.dense_cols = [c for c in self.df.columns if c.startswith("I")]

        assert self.user_col in self.sparse_cols, f"user_col {self.user_col} must be in sparse cols"
        assert self.item_col in self.sparse_cols, f"item_col {self.item_col} must be in sparse cols"

        # item 特征在稀疏特征中的索引（DIN 里要用）
        self.item_index = self.sparse_cols.index(self.item_col)

        # 每个稀疏特征的取值范围
        self.field_dims = [int(self.df[c].max()) + 1 for c in self.sparse_cols]

        # 保存基本数值
        self.labels = self.df[self.label_col].values.astype("float32")
        self.sparse_values = self.df[self.sparse_cols].values.astype("int64")
        self.dense_values = self.df[self.dense_cols].values.astype("float32")

        # ===== 构造用户历史点击序列 =====
        self.hist_items = []  # 每个样本的历史 item 序列（list[int]）
        self.hist_lens = []   # 每个样本历史长度

        user_hist = defaultdict(list)  # user_id -> list of clicked item_ids

        print("Building user behavior sequences for DIN...")
        for i, row in self.df.iterrows():
            u = row[self.user_col]
            item = row[self.item_col]
            label = row[self.label_col]

            # 当前样本历史 = 用户之前的点击 item 序列（拷贝一下）
            hist = user_hist[u].copy()
            if len(hist) > self.max_hist_len:
                hist = hist[-self.max_hist_len:]

            self.hist_items.append(hist)
            self.hist_lens.append(len(hist))

            # 更新用户点击历史：只把 label==1 的样本加入历史序列
            if label == 1:
                user_hist[u].append(item)

        print("Done. Example hist length distribution: ")
        print("  max hist len:", max(self.hist_lens), "min hist len:", min(self.hist_lens))

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        label = self.labels[idx]
        x_sparse = self.sparse_values[idx]
        x_dense = self.dense_values[idx]

        hist = self.hist_items[idx]
        hist_len = self.hist_lens[idx]

        # 右侧补零到 max_hist_len
        if hist_len == 0:
            padded = [0] * self.max_hist_len
        else:
            if hist_len >= self.max_hist_len:
                hist = hist[-self.max_hist_len :]
                hist_len = self.max_hist_len
            padded = hist + [0] * (self.max_hist_len - hist_len)

        return (
            torch.from_numpy(x_sparse),  # (F,)
            torch.from_numpy(x_dense),   # (D,)
            torch.tensor(padded, dtype=torch.long),      # (max_hist_len,)
            torch.tensor(hist_len, dtype=torch.long),    # scalar
            torch.tensor(label, dtype=torch.float32),    # scalar
        )
