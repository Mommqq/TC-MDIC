from dataclasses import dataclass
import math
from typing import Optional

import cv2
import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass
class ConsistencyEvidence:
    pred_error: Tensor
    cycle_score: Tensor
    match_probability: Tensor
    forward_log_assignment: Optional[Tensor] = None
    reverse_log_assignment: Optional[Tensor] = None


@dataclass
class ControlledSideInformation:
    category: Tensor
    detail: Tensor
    semantic_gate: Tensor
    detail_gate: Tensor
    state_logits: Tensor
    state_probabilities: Tensor
    anomaly_score: Tensor
    anomaly_mask: Tensor
    text_gate: Tensor
    category_base: Optional[Tensor] = None
    pred_error: Optional[Tensor] = None
    cycle_score: Optional[Tensor] = None
    match_probability: Optional[Tensor] = None
    forward_log_assignment: Optional[Tensor] = None
    reverse_log_assignment: Optional[Tensor] = None
    no_match_probability: Optional[Tensor] = None


class SupervisedConsistencyEstimator(nn.Module):
    def __init__(
        self,
        target_channels: int = 320,
        side_channels: int = 320,
        match_channels: int = 64,
        horizontal_radius: float = 0.5,
        vertical_radius: float = 0.125,
    ) -> None:
        super().__init__()
        self.horizontal_radius = horizontal_radius
        self.vertical_radius = vertical_radius
        self.target_projection = nn.Sequential(
            nn.Conv2d(target_channels, match_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(match_channels, match_channels, 3, padding=1),
        )
        self.side_projection = nn.Sequential(
            nn.Conv2d(side_channels, match_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(match_channels, match_channels, 3, padding=1),
        )
        self.target_dustbin = nn.Conv2d(match_channels, 1, 1)
        self.side_dustbin = nn.Conv2d(match_channels, 1, 1)
        nn.init.zeros_(self.target_dustbin.weight)
        nn.init.zeros_(self.target_dustbin.bias)
        nn.init.zeros_(self.side_dustbin.weight)
        nn.init.zeros_(self.side_dustbin.bias)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    @staticmethod
    def _positions(height: int, width: int, device: torch.device) -> Tensor:
        y, x = torch.meshgrid(
            (torch.arange(height, device=device) + 0.5) / height,
            (torch.arange(width, device=device) + 0.5) / width,
            indexing="ij",
        )
        return torch.stack((y.flatten(), x.flatten()), dim=1)

    def candidate_mask(
        self,
        target_size: tuple[int, int],
        side_size: tuple[int, int],
        device: torch.device,
    ) -> Tensor:
        target = self._positions(*target_size, device)
        side = self._positions(*side_size, device)
        distance = (target[:, None] - side[None]).abs()
        if target_size == side_size:
            return (distance[..., 0] <= self.vertical_radius) & (
                distance[..., 1] <= self.horizontal_radius
            )
        v_rad = max(self.vertical_radius, 0.5 / min(target_size[0], side_size[0]))
        h_rad = max(self.horizontal_radius, 0.5 / min(target_size[1], side_size[1]))
        return (distance[..., 0] <= v_rad) & (distance[..., 1] <= h_rad)

    def forward(self, target_quantized: Tensor, side_quantized: Tensor) -> ConsistencyEvidence:
        b, _, h, w = target_quantized.shape
        sh, sw = side_quantized.shape[-2:]
        xf = self.target_projection(target_quantized)
        yf = self.side_projection(side_quantized)
        x = F.normalize(xf.float().flatten(2).transpose(1, 2), dim=-1)
        y = F.normalize(yf.float().flatten(2).transpose(1, 2), dim=-1)
        valid = self.candidate_mask((h, w), (sh, sw), x.device)
        score = torch.bmm(x, y.transpose(1, 2)) * self.logit_scale.exp().clamp(max=30.0)
        present = side_quantized.detach().ne(0).any(dim=1).flatten(1)
        score = score.masked_fill(~(valid[None] & present[:, None]), -1e4)

        dx = self.target_dustbin(xf).float().flatten(2).transpose(1, 2)
        dy = self.side_dustbin(yf).float().flatten(2).transpose(1, 2)
        dx = dx + valid.sum(1).float().log()[None, :, None]
        dy = dy + valid.sum(0).float().log()[None, :, None]

        lf = torch.cat((score, dx), dim=2).log_softmax(dim=2)
        lr = torch.cat((score.transpose(1, 2), dy), dim=2).log_softmax(dim=2)
        f = lf.exp()[:, :, :-1]
        r = lr.exp()[:, :, :-1]
        q = f.sum(dim=2)
        c = (f * r.transpose(1, 2)).sum(dim=2)
        aligned = F.normalize(torch.bmm(f, y) / q[:, :, None].clamp_min(1e-6), dim=-1)
        error = 1.0 - (x * aligned).sum(dim=-1)
        return ConsistencyEvidence(
            pred_error=error.reshape(b, 1, h, w),
            cycle_score=c.reshape(b, 1, h, w),
            match_probability=q.reshape(b, 1, h, w),
            forward_log_assignment=lf,
            reverse_log_assignment=lr,
        )


class ConsistencyThreeStateHead(nn.Module):
    def __init__(self, hidden_channels: int = 32) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(6, hidden_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, 3, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        with torch.no_grad():
            self.network[-1].bias.copy_(torch.tensor([0.5, 0.0, -0.5]))

    def forward(self, evidence: ConsistencyEvidence) -> Tensor:
        maps = torch.cat(
            (evidence.pred_error, evidence.cycle_score, evidence.match_probability),
            dim=1,
        )
        global_context = maps.mean(dim=(2, 3), keepdim=True).expand_as(maps)
        return self.network(torch.cat((maps, global_context), dim=1))


def project_target_reliability(
    reverse_log_assignment: Tensor,
    reliability: Tensor,
    side_shape: tuple[int, int],
) -> Tensor:
    cond_reverse = reverse_log_assignment[:, :, :-1].float().softmax(dim=2)
    projected = torch.bmm(cond_reverse, reliability.float().flatten(2).transpose(1, 2))
    return projected.transpose(1, 2).reshape(reliability.shape[0], 1, *side_shape)


def gate_text_condition(text_states: Tensor, empty_states: Tensor, text_gate: Tensor) -> Tensor:
    if text_gate.ndim == 2:
        text_gate = text_gate.unsqueeze(-1)
    gate = text_gate.to(device=text_states.device, dtype=text_states.dtype).clamp(0.0, 1.0)
    empty_states = empty_states.to(device=text_states.device, dtype=text_states.dtype)
    return torch.lerp(empty_states, text_states, gate)


class ConsistencyThreeStateConditioner(nn.Module):
    ABLATIONS = (
        "none",
        "no_g1",
        "no_g2",
        "no_tcsig",
        "no_r_g1",
        "no_r_g2",
        "no_r_text",
        "no_vmgmts",
    )

    def __init__(
        self,
        category_fusion: nn.Module,
        detail_fusion: nn.Module,
        channels: int = 320,
        match_channels: int = 64,
        rejection_threshold: float = 0.75,
        unknown_usage: float = 0.25,
        side_key_threshold: float = 0.5,
    ) -> None:
        super().__init__()
        self.category_fusion = category_fusion
        self.detail_fusion = detail_fusion
        self.estimator = SupervisedConsistencyEstimator(
            target_channels=channels,
            side_channels=channels,
            match_channels=match_channels,
        )
        self.state_head = ConsistencyThreeStateHead()
        self.rejection_threshold = rejection_threshold
        self.unknown_usage = unknown_usage
        self.side_key_threshold = side_key_threshold

    def forward(
        self,
        target_quantized: Tensor,
        side_quantized: Tensor,
        side_detail: Tensor,
        object_prior: Tensor,
        reliability_override: Optional[Tensor] = None,
        ablation_variant: str = "none",
    ) -> ControlledSideInformation:
        if object_prior.ndim == 3:
            object_prior = object_prior[:, None]
        if ablation_variant == "no_vmgmts":
            object_prior = torch.ones_like(object_prior)

        remove_tcsig = ablation_variant == "no_tcsig"
        if remove_tcsig:
            batch, _, height, width = target_quantized.shape
            logits = target_quantized.new_zeros(batch, 3, height, width)
            logits[:, 0] = 20.0
            probabilities = logits.softmax(dim=1)
            reliability = target_quantized.new_ones(batch, 1, height, width)
            action_mask = torch.zeros_like(reliability, dtype=torch.bool)
            evidence = None
        else:
            evidence = self.estimator(target_quantized, side_quantized)
            logits = self.state_head(evidence)
            probabilities = logits.softmax(dim=1)
            reliability = probabilities[:, :1] + self.unknown_usage * probabilities[:, 1:2]
            action_mask = probabilities[:, 1:].sum(dim=1, keepdim=True) > self.rejection_threshold
            reliability = torch.where(action_mask, reliability, torch.ones_like(reliability))
            if reliability_override is not None:
                reliability = reliability_override.to(reliability).clamp(0.0, 1.0)

        side_available = side_quantized.detach().ne(0).any(dim=1, keepdim=True).to(reliability.dtype)
        if not remove_tcsig:
            source_reliability = project_target_reliability(
                evidence.reverse_log_assignment,
                reliability.detach(),
                side_quantized.shape[-2:],
            )
            if reliability_override is None:
                source_reliability = source_reliability * side_available
        else:
            source_reliability = torch.ones_like(side_available)

        remove_g1_gate = ablation_variant in {"no_g1", "no_r_g1", "no_tcsig"}
        g1_prior = torch.ones_like(object_prior) if ablation_variant == "no_g1" else object_prior
        g1_validity = (
            side_available
            if remove_g1_gate
            else (source_reliability > self.side_key_threshold).to(reliability.dtype)
        )
        full = self.category_fusion(
            side_quantized,
            target_quantized,
            g1_prior,
            side_validity=g1_validity,
        )
        base = self.category_fusion(
            torch.zeros_like(side_quantized),
            target_quantized,
            torch.zeros_like(object_prior),
            side_validity=torch.zeros_like(object_prior),
        )
        category = full if remove_g1_gate else base + reliability * (full - base)

        if ablation_variant == "no_g2":
            detail_reliability = torch.ones_like(side_detail[:, :1])
            detail = side_detail
        else:
            detail_candidate = self.detail_fusion(object_prior, side_detail)
            if ablation_variant in {"no_r_g2", "no_tcsig"}:
                detail_reliability = torch.ones_like(detail_candidate[:, :1])
                detail = detail_candidate
            else:
                detail_reliability = (
                    source_reliability
                    if target_quantized.shape[-2:] != side_quantized.shape[-2:]
                    else reliability
                )
                detail = detail_reliability * detail_candidate

        text_gate = (
            torch.ones_like(reliability.mean(dim=(2, 3)))
            if ablation_variant in {"no_r_text", "no_tcsig"}
            else reliability.mean(dim=(2, 3))
        )
        return ControlledSideInformation(
            category=category,
            detail=detail,
            semantic_gate=reliability,
            detail_gate=detail_reliability,
            state_logits=logits,
            state_probabilities=probabilities,
            anomaly_score=probabilities[:, 1:].sum(dim=1, keepdim=True),
            anomaly_mask=action_mask.to(reliability.dtype),
            text_gate=text_gate,
            category_base=base,
            pred_error=None if evidence is None else evidence.pred_error,
            cycle_score=None if evidence is None else evidence.cycle_score,
            match_probability=None if evidence is None else evidence.match_probability,
            forward_log_assignment=None if evidence is None else evidence.forward_log_assignment,
            reverse_log_assignment=None if evidence is None else evidence.reverse_log_assignment,
            no_match_probability=None if evidence is None else 1.0 - evidence.match_probability,
        )


def stereo_pseudo_matches(target_image, side_image, grid, side_grid=None):
    images = [
        ((image.detach().cpu().float().permute(1, 2, 0).numpy() + 1.0) * 127.5)
        .round()
        .clip(0, 255)
        .astype(np.uint8)
        for image in (target_image, side_image)
    ]
    left, right = [cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) for image in images]
    options = dict(
        numDisparities=64,
        blockSize=5,
        P1=200,
        P2=800,
        uniquenessRatio=15,
        speckleWindowSize=50,
        speckleRange=1,
        disp12MaxDiff=1,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    dl = cv2.StereoSGBM_create(minDisparity=0, **options).compute(left, right).astype(np.float32) / 16.0
    dr = cv2.StereoSGBM_create(minDisparity=-64, **options).compute(right, left).astype(np.float32) / 16.0
    height, width = left.shape
    yy, xx = np.indices(left.shape)
    xr = xx - dl
    rounded = np.rint(xr).astype(int).clip(0, width - 1)
    lr_error = np.abs(dl + dr[yy, rounded])
    photo = np.abs(images[0].astype(np.float32) - images[1][yy, rounded].astype(np.float32)).mean(2) / 255.0
    gray = left.astype(np.float32)
    texture = np.sqrt(np.maximum(0.0, cv2.blur(gray * gray, (5, 5)) - cv2.blur(gray, (5, 5)) ** 2))
    valid = (dl > 0.5) & (xr >= 0) & (xr < width) & (lr_error < 1.0) & (photo < 0.08) & (texture > 3.0)

    gh, gw = grid
    sh, sw = side_grid or grid
    ys = np.rint((np.arange(gh) + 0.5) * height / gh - 0.5).astype(int)
    xs = np.rint((np.arange(gw) + 0.5) * width / gw - 0.5).astype(int)
    forward = np.full((gh, gw), -100, dtype=np.int64)
    reverse = np.full((sh, sw), -100, dtype=np.int64)
    quality = np.full((sh, sw), np.inf)

    for row, y in enumerate(ys):
        for col, x in enumerate(xs):
            if not valid[y, x]:
                continue
            side_row = min(sh - 1, int((y + 0.5) * sh / height))
            mapped = (xr[y, x] + 0.5) * sw / width - 0.5
            side_col = int(np.rint(mapped))
            if not 0 <= side_col < sw or abs(mapped - side_col) > 0.35:
                continue
            score = float(lr_error[y, x] + photo[y, x])
            if score >= quality[side_row, side_col]:
                continue
            previous = reverse[side_row, side_col]
            if previous >= 0:
                forward.flat[previous] = -100
            quality[side_row, side_col] = score
            forward[row, col] = side_row * sw + side_col
            reverse[side_row, side_col] = row * gw + col
    return torch.from_numpy(forward).flatten(), torch.from_numpy(reverse).flatten()


def corruption_supervision(forward, reverse, side_states, mode, target_grid=None):
    b, h, w = side_states.shape
    n = h * w
    nt = forward.shape[1]
    target_grid = target_grid or (h, w)
    forward, reverse = forward.clone(), reverse.clone()
    if mode in ("shuffle", "global_drop"):
        forward.fill_(n)
        reverse.fill_(nt)
        label_value = 2 if mode == "shuffle" else 1
        return forward, reverse, side_states.new_full((b, *target_grid), label_value)
    states = side_states.flatten(1).gather(1, forward.clamp(min=0, max=n - 1))
    states = states.masked_fill(forward < 0, -100)
    affected = states > 0
    forward[affected] = n
    reverse[side_states.flatten(1) > 0] = nt
    return forward, reverse, states.reshape(b, *target_grid)


def supervised_matching_loss(forward_logp, reverse_logp, forward, reverse):
    terms = []
    for logp, labels in ((forward_logp, forward), (reverse_logp, reverse)):
        valid = labels >= 0
        nll = -logp.gather(2, labels.clamp_min(0)[:, :, None]).squeeze(2)
        matched = valid & (labels < logp.shape[-1] - 1)
        groups = [nll[mask].mean() for mask in (matched, valid & ~matched) if mask.any()]
        if groups:
            terms.append(torch.stack(groups).mean())
    return torch.stack(terms).mean() if terms else (forward_logp.sum() + reverse_logp.sum()) * 0.0


def supervised_state_loss(logits, labels, support_cost=4.0):
    nll = -logits.float().log_softmax(dim=1).gather(1, labels.clamp_min(0)[:, None]).squeeze(1)
    groups = [
        nll[labels == k].mean() * (support_cost if k == 0 else 1.0)
        for k in range(3)
        if (labels == k).any()
    ]
    return torch.stack(groups).mean() if groups else logits.sum() * 0.0
