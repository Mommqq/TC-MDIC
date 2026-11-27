import math
from types import SimpleNamespace

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F


class HParams(SimpleNamespace):
    def __init__(self, *args, **kwargs):
        if len(args) == 0:
            super().__init__(**kwargs)
        else:
            if isinstance(args[0], dict):
                super().__init__(**args[0])
            else:
                super().__init__(**vars(args[0]))
            self.add(**kwargs)

    def __getitem__(self, key):
        return self.__dict__[key]

    def __setitem__(self, key, value):
        self.__dict__[key] = value

    def __contains__(self, key):
        return key in self.__dict__

    def add(self, *args, overwrite: bool = False, **kwargs):
        if len(args) == 0:
            for k, v in kwargs.items():
                self.__dict__[k] = v
            return self
        for hp in args:
            if isinstance(hp, dict):
                self.add(**hp, overwrite=overwrite)
            else:
                self.add(**vars(hp), overwrite=overwrite)
        self.add(**kwargs, overwrite=overwrite)
        return self

    def clone(self):
        return HParams(self)


_HP_BASE = HParams(
    codebook_bits=None,
    latent_shape=None,
    dim=128,
    n_heads=4,
    n_blocks=4,
    dk=128 // 4,
    dv=128 // 4,
    dff=128 * 4,
)


class DecoderBlock(nn.Module):
    def __init__(self, dim, dk, dv, dff, n_heads, dropout=0.1):
        super().__init__()
        self.multi_head_attn = nn.MultiheadAttention(
            dim, n_heads, dropout=dropout, bias=True, add_bias_kv=False, batch_first=True
        )
        self.layernorm1 = nn.LayerNorm(dim, elementwise_affine=True)
        self.feedforward = nn.Sequential(
            nn.Linear(dim, dff, bias=True),
            nn.GELU(),
            nn.Linear(dff, dim, bias=True),
        )
        self.layernorm2 = nn.LayerNorm(dim, elementwise_affine=True)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, mask=None):
        out, _ = self.multi_head_attn(x, x, x, attn_mask=mask)
        x = self.layernorm1(self.dropout(out) + x)
        out = self.feedforward(x)
        return self.layernorm2(self.dropout(out) + x)


class PositionalEncoder(nn.Module):
    def __init__(self, dim, latent_shape, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.length = latent_shape[1] * latent_shape[2] + 1
        pos_enc = self._build_encoding(self.length, dim, torch.device("cpu"))
        self.register_buffer("pos_enc", pos_enc)
        self.dropout = nn.Dropout(p=dropout)

    @staticmethod
    def _build_encoding(seq_len, dim, device):
        pos_enc = torch.zeros(seq_len, dim, device=device)
        pos = torch.arange(0, seq_len, device=device).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2, device=device) * -(math.log(10000.0) / dim))
        pos_enc[:, 0::2] = torch.sin(pos * div)
        pos_enc[:, 1::2] = torch.cos(pos * div)
        return pos_enc

    def forward(self, x):
        seq_len = x.size(1)
        if self.pos_enc is None or self.pos_enc.size(0) != seq_len:
            self.pos_enc = self._build_encoding(seq_len, self.dim, x.device)
        return self.dropout(x + self.pos_enc.to(device=x.device, dtype=x.dtype))


class LearnedEmbedding(nn.Module):
    def __init__(self, codebook_size, dim=128):
        super().__init__()
        self.emb = nn.Embedding(codebook_size + 1, dim)
        self.dim = dim

    def forward(self, x):
        return self.emb(x)


class LatentTransformer(nn.Module):
    def __init__(self, *, latent_shape, codebook_bits: int, dropout=0.1, **kwargs):
        super().__init__()
        self.hp = _HP_BASE.clone()
        self.hp.latent_shape = latent_shape
        self.hp.codebook_bits = codebook_bits
        for k, v in kwargs.items():
            self.hp[k] = v

        vocab_size = 2 ** self.hp.codebook_bits
        self.embedding = LearnedEmbedding(vocab_size, self.hp.dim)
        self.encoder = PositionalEncoder(self.hp.dim, self.hp.latent_shape, dropout)
        self.blocks = nn.ModuleList([
            DecoderBlock(self.hp.dim, self.hp.dk, self.hp.dv, self.hp.dff, self.hp.n_heads, dropout)
            for _ in range(self.hp.n_blocks)
        ])
        self.linear = nn.Linear(self.hp.dim, vocab_size, bias=True)

    def forward(self, x):
        batch_size = x.shape[0]
        x = x.reshape(batch_size, -1)
        codebook_size = 2 ** self.hp.codebook_bits
        x = torch.clamp(x, 0, codebook_size - 1)
        seq_len = x.size(1)
        mask = torch.triu(
            torch.ones(seq_len + 1, seq_len + 1, dtype=torch.bool, device=x.device),
            diagonal=1,
        )
        start_token = torch.full((batch_size, 1), codebook_size, dtype=torch.long, device=x.device)
        x = torch.cat((start_token, x), dim=1)
        out = self.encoder(self.embedding(x))
        for block in self.blocks:
            out = block(out, mask)
        logits = self.linear(out[:, :-1, :])
        prob = F.softmax(logits, dim=-1)
        return logits, prob


def _selected_probabilities(probabilities: Tensor, indices: Tensor) -> Tensor:
    sequence = indices.reshape(indices.shape[0], -1)
    return probabilities.gather(2, sequence.unsqueeze(-1)).squeeze(-1).clamp_min(1e-9)


def entropy_rate_nats(probabilities: Tensor, indices: Tensor, num_pixels: int) -> Tensor:
    selected = _selected_probabilities(probabilities, indices)
    return -selected.log().sum() / (indices.shape[0] * num_pixels)


def entropy_bpp_bits(probabilities: Tensor, indices: Tensor, num_pixels: int) -> Tensor:
    selected = _selected_probabilities(probabilities, indices)
    return -selected.log2().sum() / (indices.shape[0] * num_pixels)
