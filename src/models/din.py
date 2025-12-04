import torch
import torch.nn as nn
from typing import List
from layers.attention import DINAttention


class DIN(nn.Module):
    """
    DIN 模型：
    - 使用一个大 embedding 覆盖所有稀疏特征
    - 使用 C3 作为 item 特征，基于用户历史点击序列做注意力汇聚
    """

    def __init__(
        self,
        field_dims: List[int],
        num_dense: int,
        item_field_index: int,
        embed_dim: int = 8,
        mlp_dims=(128, 64),
        dropout: float = 0.2,
        max_hist_len: int = 20,
    ):
        super().__init__()
        self.field_dims = field_dims
        self.num_dense = num_dense
        self.item_field_index = item_field_index
        self.max_hist_len = max_hist_len

        # 计算 offsets
        offsets = torch.tensor([0] + field_dims[:-1], dtype=torch.long).cumsum(0)
        self.register_buffer("offsets", offsets)

        total_sparse_dim = sum(field_dims)

        # Embedding
        self.embedding = nn.Embedding(total_sparse_dim, embed_dim)
        nn.init.xavier_uniform_(self.embedding.weight)

        # DIN Attention
        self.attention = DINAttention(embed_dim=embed_dim, hidden_units=(80, 40))

        # MLP 输入维度：
        # - 所有稀疏特征 embedding flatten: len(field_dims) * embed_dim
        # - dense 特征: num_dense
        # - 历史兴趣向量 hist_vec: embed_dim
        mlp_input_dim = len(field_dims) * embed_dim + num_dense + embed_dim

        layers = []
        input_dim = mlp_input_dim
        for dim in mlp_dims:
            layers.append(nn.Linear(input_dim, dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            input_dim = dim
        layers.append(nn.Linear(input_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x_sparse, x_dense, hist_items, hist_len):
        """
        x_sparse:  (B, F)
        x_dense:   (B, num_dense)
        hist_items:(B, L)   历史 item 序列（C3 的取值）
        hist_len:  (B,)     每条样本的有效长度
        """
        B = x_sparse.size(0)

        # ------- 普通特征 embedding -------
        x = x_sparse + self.offsets  # (B, F)
        emb_all = self.embedding(x)  # (B, F, D)

        # ------- target item embedding -------
        item_offset = self.offsets[self.item_field_index]
        target_item_ids = x_sparse[:, self.item_field_index]  # (B,)
        target_item_emb = self.embedding(target_item_ids + item_offset)  # (B, D)

        # ------- 历史 item embedding -------
        # hist_items: (B, L) 存的是 “原始 C3 的取值”，同样需要加上 offset
        # hist_items_with_offset = hist_items + item_offset  # (B, L)
        # hist_emb = self.embedding(hist_items_with_offset)  # (B, L, D)
        mask = (hist_items > 0).unsqueeze(-1)  # (B, L, 1)
        hist_items_with_offset = hist_items + item_offset
        hist_emb = self.embedding(hist_items_with_offset)
        hist_emb = hist_emb * mask  # padding 部分 embedding 全 0


        # ------- DIN Attention，得到历史兴趣向量 -------
        hist_vec = self.attention(target_item_emb, hist_emb, hist_len)  # (B, D)

        # ------- 拼接 & 送入 MLP -------
        deep_input = emb_all.view(B, -1)  # (B, F*D)
        deep_input = torch.cat([deep_input, x_dense, hist_vec], dim=1)  # (B, F*D + num_dense + D)

        logits = self.mlp(deep_input).squeeze(-1)  # (B,)
        return logits  # 注意：这里返回的是 logits，不是 sigmoid 后的概率
