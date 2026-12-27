import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import P


class ClockNet(nn.Module):
    """One attention layer and one MLP, no layer norm.

    The input is three tokens: a, b and "=". The answer is read off the "=" token.
    """

    def __init__(self, dim=64, heads=4, hidden=256):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        scale = 1 / math.sqrt(dim)

        self.embed = nn.Parameter(torch.randn(P + 1, dim) * scale)  # the last row is "="
        self.position = nn.Parameter(torch.randn(3, dim) * scale)

        self.query = nn.Parameter(torch.randn(dim, dim) * scale)
        self.key = nn.Parameter(torch.randn(dim, dim) * scale)
        self.value = nn.Parameter(torch.randn(dim, dim) * scale)
        self.attn_out = nn.Parameter(torch.randn(dim, dim) * scale)

        self.mlp_in = nn.Parameter(torch.randn(dim, hidden) * scale)
        self.mlp_bias = nn.Parameter(torch.zeros(hidden))
        self.mlp_out = nn.Parameter(torch.randn(hidden, dim) / math.sqrt(hidden))

        self.unembed = nn.Parameter(torch.randn(dim, P) * scale)

    def split_heads(self, x):
        # (batch, tokens, dim) -> (batch, heads, tokens, head_dim)
        return x.view(x.shape[0], x.shape[1], self.heads, self.head_dim).transpose(1, 2)

    def forward(self, pairs):
        equals = torch.full((len(pairs), 1), P)
        x = self.embed[torch.cat([pairs, equals], dim=1)] + self.position
        last = x[:, 2:]  # only "=" has to look at the other tokens

        q = self.split_heads(last @ self.query)
        k = self.split_heads(x @ self.key)
        v = self.split_heads(x @ self.value)
        weights = F.softmax(q @ k.transpose(-1, -2) / math.sqrt(self.head_dim), dim=-1)
        attended = (weights @ v).transpose(1, 2).reshape(len(pairs), -1)

        h = x[:, 2] + attended @ self.attn_out
        h = h + F.relu(h @ self.mlp_in + self.mlp_bias) @ self.mlp_out
        return h @ self.unembed
