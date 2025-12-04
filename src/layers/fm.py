# src/layers/fm.py
import torch
import torch.nn as nn


class FactorizationMachine(nn.Module):
    """
    二阶 FM 部分：
    0.5 * ( (sum v)^2 - sum (v^2) )
    """

    def __init__(self, reduce_sum=True):
        super().__init__()
        self.reduce_sum = reduce_sum

    def forward(self, x):
        """
        x: (batch_size, num_fields, embed_dim)
        """
        square_of_sum = torch.sum(x, dim=1) ** 2         # (B, D)
        sum_of_square = torch.sum(x ** 2, dim=1)         # (B, D)
        ix = square_of_sum - sum_of_square               # (B, D)
        if self.reduce_sum:
            ix = 0.5 * torch.sum(ix, dim=1, keepdim=True)  # (B, 1)
        else:
            ix = 0.5 * ix  # (B, D)
        return ix
