import torch
import torch.nn as nn
import torch.nn.functional as F


class CSIfusion(nn.Module):
    def __init__(self, dim=320, num_heads=8, depth=2):
        super().__init__()
        self.dim = dim
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.pos_embed = nn.Parameter(torch.randn(1, 10000, dim))
        self.proj_out = nn.Linear(dim, dim)

    def forward(self, z_hat_cor, z_hat_target, common_mask, side_validity=None):
        b, c, h, w = z_hat_cor.shape
        _, _, h1, w1 = z_hat_target.shape

        cor_flat = z_hat_cor.flatten(2).transpose(1, 2)
        tgt_flat = z_hat_target.flatten(2).transpose(1, 2)
        mask_flat = common_mask.flatten(1).unsqueeze(-1)
        cor_common = cor_flat * mask_flat

        fused = torch.cat([cor_common, tgt_flat], dim=1)
        fused = fused + self.pos_embed[:, :fused.shape[1], :]

        key_padding_mask = None
        if side_validity is not None:
            if side_validity.ndim == 4:
                side_validity = side_validity.squeeze(1)
            invalid_side = side_validity.reshape(b, h * w) <= 0
            valid_target = torch.zeros(b, h1 * w1, device=fused.device, dtype=torch.bool)
            key_padding_mask = torch.cat([invalid_side, valid_target], dim=1)

        fused_out = self.transformer(fused, src_key_padding_mask=key_padding_mask)
        fused_target = self.proj_out(fused_out[:, -h1 * w1:, :])
        return fused_target.transpose(1, 2).reshape(b, c, h1, w1)


class MaskGuidedFusionBlock(nn.Module):
    def __init__(self, channels=320, num_res=3):
        super().__init__()
        self.C = channels
        self.num_res = num_res

        self.mr1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.mr2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.mr3 = nn.Conv2d(128, channels, kernel_size=3, padding=1)
        self.mr_act = nn.Sigmoid()

        self.softsign = nn.Softsign()
        self.ig1 = nn.Conv2d(channels, channels, kernel_size=1)
        self.ig2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

        mid = channels // 2
        self.res3x3 = nn.ModuleList([
            nn.Conv2d(channels, mid, kernel_size=3, padding=1) for _ in range(num_res)
        ])
        self.res1x1 = nn.ModuleList([
            nn.Conv2d(mid, channels, kernel_size=1) for _ in range(num_res)
        ])

    def forward(self, m, f):
        if m.ndim == 3:
            m = m.unsqueeze(1)
        g = F.relu(self.mr1(m), inplace=True)
        g = F.relu(self.mr2(g), inplace=True)
        g = self.mr_act(self.mr3(g))

        x = F.relu(self.ig1(f), inplace=True)
        x = F.relu(self.ig2(x), inplace=True)
        for k in range(self.num_res):
            r = F.relu(self.res3x3[k](x), inplace=True)
            r = self.res1x1[k](r)
            x = x + r
        h = self.softsign(torch.tanh(x))
        return f + g * h
