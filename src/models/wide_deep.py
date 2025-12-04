# src/models/wide_deep.py
import torch
import torch.nn as nn
from typing import List


class WideDeep(nn.Module):
    def __init__(
        self,
        field_dims: List[int],
        num_dense: int,
        embed_dim: int = 16,
        mlp_dims=(128, 64),
        dropout=0.2,
    ):
        super().__init__()
        self.field_dims = field_dims
        self.num_dense = num_dense
        self.embed_dim = embed_dim

        # 为了用一个 Embedding 存所有稀疏特征，计算 offset
        # 比如 field_dims = [10, 20, 30]
        # offsets = [0, 10, 30]
        offsets = torch.tensor(
            [0] + field_dims[:-1], dtype=torch.long
        ).cumsum(0)
        self.register_buffer("offsets", offsets)

        total_sparse_dim = sum(field_dims)

        # wide 部分：每个稀疏特征一个权重
        self.wide_embedding = nn.Embedding(total_sparse_dim, 1)

        # deep 部分 embedding
        self.deep_embedding = nn.Embedding(total_sparse_dim, embed_dim)

        # MLP 输入维度：所有稀疏 embedding flatten + dense 特征
        mlp_input_dim = len(field_dims) * embed_dim + num_dense
        layers = []
        input_dim = mlp_input_dim
        for dim in mlp_dims:
            layers.append(nn.Linear(input_dim, dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            input_dim = dim
        layers.append(nn.Linear(input_dim, 1))
        self.mlp = nn.Sequential(*layers)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x_sparse, x_dense):
        """
        x_sparse: (batch_size, num_sparse)  int64
        x_dense:  (batch_size, num_dense)  float32
        """
        # 映射到统一 embedding 空间
        x = x_sparse + self.offsets  # (B, F)

        # wide 部分
        wide_out = self.wide_embedding(x).sum(dim=1)  # (B, 1)

        # deep 部分
        deep_emb = self.deep_embedding(x)             # (B, F, D)
        deep_emb = deep_emb.view(deep_emb.size(0), -1)  # (B, F*D)
        deep_input = torch.cat([deep_emb, x_dense], dim=1)  # (B, F*D + dense)
        deep_out = self.mlp(deep_input)               # (B, 1)

        # wide + deep
        out = wide_out + deep_out
        out = self.sigmoid(out).squeeze(-1)
        return out
