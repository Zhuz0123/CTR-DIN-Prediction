import torch
import torch.nn as nn


class DINAttention(nn.Module):
    """
    DIN 中使用的本地激活单元（activation unit）：
    输入：
      - query:   (B, D)     当前 target item 的 embedding
      - keys:    (B, L, D)  历史 item 的 embedding 序列
      - lengths: (B,)       每个样本有效历史长度
    输出：
      - output:  (B, D)     加权后的历史兴趣向量
    """

    def __init__(self, embed_dim: int, hidden_units=(80, 40)):
        super().__init__()
        layers = []
        input_dim = embed_dim * 4  # [k, q, k-q, k*q] 拼在一起
        for dim in hidden_units:
            layers.append(nn.Linear(input_dim, dim))
            layers.append(nn.ReLU())
            input_dim = dim
        layers.append(nn.Linear(input_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, query, keys, lengths):
        """
        query:  (B, D)
        keys:   (B, L, D)
        lengths:(B,)
        """
        B, L, D = keys.size()
        # 扩展 query 到 (B, L, D)
        q = query.unsqueeze(1).expand(-1, L, -1)

        # [k, q, k-q, k*q]
        att_input = torch.cat([keys, q, keys - q, keys * q], dim=-1)  # (B, L, 4D)
        att_out = self.mlp(att_input).squeeze(-1)  # (B, L)

        # mask：对超过真实长度的位置设为 -inf
        device = keys.device
        mask = torch.arange(L, device=device).unsqueeze(0) >= lengths.unsqueeze(1)  # (B, L)
        # att_out = att_out.masked_fill(mask, float("-inf"))

        # # softmax 得到权重
        # att_weight = torch.softmax(att_out, dim=-1)  # (B, L)

        att_out = att_out.masked_fill(mask, float("-1e9"))  # 避免 -inf 溢出
        att_weight = torch.softmax(att_out, dim=-1)
        att_weight = att_weight.masked_fill(mask.squeeze(-1) if att_weight.dim()==3 else mask, 0.0)

        # 加权 sum： (B, 1, L) x (B, L, D) = (B, 1, D)
        output = torch.bmm(att_weight.unsqueeze(1), keys).squeeze(1)  # (B, D)
        return output
