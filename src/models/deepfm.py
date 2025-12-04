# src/models/deepfm.py
import torch
import torch.nn as nn
from typing import List
from layers.fm import FactorizationMachine


class DeepFM(nn.Module):
    def __init__(
        self,
        field_dims: List[int],
        num_dense: int,
        # embed_dim: int = 16,
        embed_dim: int = 8,
        mlp_dims=(128, 64),
        dropout=0.2,
    ):
        super().__init__()
        self.field_dims = field_dims
        self.num_dense = num_dense

        offsets = torch.tensor(
            [0] + field_dims[:-1], dtype=torch.long
        ).cumsum(0)
        self.register_buffer("offsets", offsets)

        total_sparse_dim = sum(field_dims)

        # 一阶线性部分
        self.linear = nn.Embedding(total_sparse_dim, 1)
        nn.init.zeros_(self.linear.weight)  # linear layer start small

        # embedding 用于 FM & Deep 部分
        self.embedding = nn.Embedding(total_sparse_dim, embed_dim)
        nn.init.xavier_uniform_(self.embedding.weight)   # ← ensure stable scale：解决学习初期梯度爆炸问题
        self.fm = FactorizationMachine(reduce_sum=True)

        # Deep 部分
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
        x = x_sparse + self.offsets  # (B,F)

        # 线性部分
        linear_part = self.linear(x).sum(dim=1)  # (B,1)

        # embedding for FM & Deep
        emb = self.embedding(x)                  # (B,F,D)

        # FM 二阶部分
        fm_part = self.fm(emb)                   # (B,1)

        # Deep 部分
        deep_input = emb.view(emb.size(0), -1)   # (B, F*D)
        deep_input = torch.cat([deep_input, x_dense], dim=1)
        deep_part = self.mlp(deep_input)         # (B,1)

        out = linear_part + fm_part + deep_part
        out = self.sigmoid(out).squeeze(-1)
        return out
