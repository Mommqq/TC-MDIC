from dataclasses import dataclass

from compressai.layers import AttentionBlock, conv3x3
from compressai.models.utils import conv
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin
from diffusers.utils import BaseOutput
import torch
from torch import Tensor
import torch.nn as nn
from vector_quantize_pytorch import VectorQuantize


def conv1x1(in_ch: int, out_ch: int, stride: int = 1) -> nn.Module:
    return nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride)


class ResidualBottleneckBlock(nn.Module):
    def __init__(self, in_ch: int):
        super().__init__()
        self.layers = nn.Sequential(
            conv1x1(in_ch, in_ch // 2),
            nn.ReLU(inplace=True),
            conv3x3(in_ch // 2, in_ch // 2),
            nn.ReLU(inplace=True),
            conv1x1(in_ch // 2, in_ch),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.layers(x)


def quantize_frozen_active_codes(quantizer, tokens):
    embed = quantizer._codebook.embed
    active = embed[0].detach().float().norm(dim=-1) > 1e-8
    if active.all():
        return quantizer(tokens, freeze_codebook=True)
    original_ids = active.nonzero(as_tuple=False).flatten()

    def candidates(book):
        selected = book[:, original_ids]
        return selected[:, None, None].expand(-1, tokens.shape[0], tokens.shape[1], -1, -1)

    values, compact_ids, loss = quantizer(
        tokens, freeze_codebook=True, codebook_transform_fn=candidates,
    )
    return values, original_ids[compact_ids], loss


@dataclass
class HyperEncoderOutput(BaseOutput):
    z: torch.FloatTensor = None
    z_hat: torch.FloatTensor = None
    indices: torch.IntTensor = None
    commit_loss: torch.FloatTensor = None


class HyperEncoder(ModelMixin, ConfigMixin):
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(
        self,
        in_channels: int = 4,
        N: int = 192,
        M: int = 320,
        codebook_dim: int = 32,
        cfg_ss: int = 64,
        cfg_cs: int = 256,
    ):
        super().__init__()
        self.backbone = nn.Sequential(
            conv1x1(in_channels, N) if cfg_ss >= 16 else conv(in_channels, N),
            ResidualBottleneckBlock(N),
            ResidualBottleneckBlock(N),
            ResidualBottleneckBlock(N),
            conv1x1(N, N) if cfg_ss >= 32 else conv(N, N),
            ResidualBottleneckBlock(N),
            ResidualBottleneckBlock(N),
            ResidualBottleneckBlock(N),
            AttentionBlock(N),
            conv1x1(N, N) if cfg_ss == 64 else conv(N, N),
            ResidualBottleneckBlock(N),
            ResidualBottleneckBlock(N),
            ResidualBottleneckBlock(N),
            conv1x1(N, M),
            AttentionBlock(M),
        )
        self.quantizer = VectorQuantize(
            dim=M,
            codebook_size=cfg_cs,
            use_cosine_sim=True,
            codebook_dim=codebook_dim,
        )

    def forward(self, z: Tensor) -> HyperEncoderOutput:
        z = self.backbone(z)
        z_perm = z.permute(0, 2, 3, 1)
        b, h, w, c = z_perm.shape
        z_perm = z_perm.reshape(b, -1, c)
        if getattr(self, "exclude_inactive_vq_codes", False):
            z_hat, indices, commit_loss = quantize_frozen_active_codes(self.quantizer, z_perm)
        else:
            z_hat, indices, commit_loss = self.quantizer(
                z_perm,
                freeze_codebook=getattr(self, "freeze_codebook_ema", False),
            )
        z_hat = z_hat.view(b, h, w, c).permute(0, 3, 1, 2)
        indices = indices.view(b, h, w)
        return HyperEncoderOutput(z=z, z_hat=z_hat, indices=indices, commit_loss=commit_loss)


class HyperEncoderCor(ModelMixin, ConfigMixin):
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(
        self,
        in_channels: int = 4,
        N: int = 192,
        M: int = 320,
        codebook_dim: int = 32,
        cfg_ss: int = 64,
        cfg_cs: int = 256,
    ):
        super().__init__()
        self.backbone = nn.Sequential(
            conv1x1(in_channels, N),
            ResidualBottleneckBlock(N),
            ResidualBottleneckBlock(N),
            ResidualBottleneckBlock(N),
            conv1x1(N, N),
            ResidualBottleneckBlock(N),
            ResidualBottleneckBlock(N),
            ResidualBottleneckBlock(N),
            AttentionBlock(N),
            conv1x1(N, N),
            ResidualBottleneckBlock(N),
            ResidualBottleneckBlock(N),
            ResidualBottleneckBlock(N),
            conv1x1(N, M),
            AttentionBlock(M),
        )
        self.quantizer = VectorQuantize(
            dim=M,
            codebook_size=cfg_cs,
            use_cosine_sim=True,
            codebook_dim=codebook_dim,
        )

    def forward(self, z: Tensor) -> HyperEncoderOutput:
        z = self.backbone(z)
        z_perm = z.permute(0, 2, 3, 1)
        b, h, w, c = z_perm.shape
        z_perm = z_perm.reshape(b, -1, c)
        if getattr(self, "exclude_inactive_vq_codes", False):
            z_hat, indices, commit_loss = quantize_frozen_active_codes(self.quantizer, z_perm)
        else:
            z_hat, indices, commit_loss = self.quantizer(
                z_perm,
                freeze_codebook=getattr(self, "freeze_codebook_ema", False),
            )
        z_hat = z_hat.view(b, h, w, c).permute(0, 3, 1, 2)
        indices = indices.view(b, h, w)
        return HyperEncoderOutput(z=z, z_hat=z_hat, indices=indices, commit_loss=commit_loss)
