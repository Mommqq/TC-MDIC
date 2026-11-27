import os
import re

from lpips import LPIPS
from lpips.lpips import spatial_average, upsample
import torch
from torch.nn.parallel import DistributedDataParallel as DDP


def prob_mask_like(shape, prob, device):
    if prob == 1:
        return torch.ones(shape, device=device, dtype=torch.bool)
    if prob == 0:
        return torch.zeros(shape, device=device, dtype=torch.bool)
    return torch.zeros(shape, device=device).float().uniform_(0, 1) < prob


def clean_text_batch(texts):
    cleaned = []
    for text in texts:
        text = text.lower().strip()
        text = re.sub(r"^a blurry image of\s+", "", text)
        text = re.sub(r"^a image of\s+", "", text)
        text = re.sub(r"\b(blurry|unclear|distorted|out of focus|picture|low quality)\b", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        cleaned.append(text)
    return cleaned


def normalize_tensor(x, eps=1e-8):
    norm_factor = torch.sqrt(torch.sum(x ** 2 + eps, dim=1, keepdim=True))
    return x / norm_factor


class NormFixLPIPS(LPIPS):
    def train(self, mode: bool = True) -> "NormFixLPIPS":
        return super().train(False)

    def forward(self, in0, in1, retPerLayer=False, normalize=False):
        if normalize:
            in0 = 2 * in0 - 1
            in1 = 2 * in1 - 1
        in0_input, in1_input = (
            (self.scaling_layer(in0), self.scaling_layer(in1))
            if self.version == "0.1"
            else (in0, in1)
        )
        outs0, outs1 = self.net.forward(in0_input), self.net.forward(in1_input)
        diffs = {}
        for kk in range(self.L):
            f0 = normalize_tensor(outs0[kk])
            f1 = normalize_tensor(outs1[kk])
            diffs[kk] = (f0 - f1) ** 2

        if self.lpips:
            if self.spatial:
                res = [upsample(self.lins[kk](diffs[kk]), out_HW=in0.shape[2:]) for kk in range(self.L)]
            else:
                res = [spatial_average(self.lins[kk](diffs[kk]), keepdim=True) for kk in range(self.L)]
        else:
            if self.spatial:
                res = [upsample(diffs[kk].sum(dim=1, keepdim=True), out_HW=in0.shape[2:]) for kk in range(self.L)]
            else:
                res = [spatial_average(diffs[kk].sum(dim=1, keepdim=True), keepdim=True) for kk in range(self.L)]

        val = sum(res)
        if retPerLayer:
            return (val, res)
        return val


def unwrap_model(module):
    if isinstance(module, DDP):
        return module.module
    return module


def save_checkpoint(
    output_dir,
    epoch,
    global_step,
    best_metric,
    unet,
    hyper_enc,
    hyper_enc_cor,
    common_prior,
    conditioner,
    entropy_model,
    mask_predictor,
    optimizer=None,
    lr_scheduler=None,
    scaler=None,
    filename="checkpoint.pt",
):
    os.makedirs(output_dir, exist_ok=True)
    ckpt = {
        "epoch": epoch,
        "global_step": global_step,
        "best_metric": best_metric,
        "unet_state_dict": unwrap_model(unet).state_dict(),
        "hyper_enc_state_dict": unwrap_model(hyper_enc).state_dict(),
        "hyper_enc_cor_state_dict": unwrap_model(hyper_enc_cor).state_dict(),
        "commonG_state_dict": unwrap_model(common_prior).state_dict(),
        "tcsvt_conditioner_state_dict": unwrap_model(conditioner).state_dict(),
        "EM_state_dict": unwrap_model(entropy_model).state_dict(),
        "maskP_state_dict": unwrap_model(mask_predictor).state_dict(),
        "codebook_ema_frozen": getattr(unwrap_model(hyper_enc), "freeze_codebook_ema", False),
        "inactive_vq_codes_excluded": getattr(unwrap_model(hyper_enc), "exclude_inactive_vq_codes", False),
    }
    if optimizer is not None:
        ckpt["optimizer_state_dict"] = optimizer.state_dict()
    if lr_scheduler is not None:
        ckpt["lr_scheduler_state_dict"] = lr_scheduler.state_dict()
    if scaler is not None:
        ckpt["scaler_state_dict"] = scaler.state_dict()

    ckpt_path = os.path.join(output_dir, filename)
    temp_path = ckpt_path + ".tmp"
    torch.save(ckpt, temp_path)
    os.replace(temp_path, ckpt_path)
    return ckpt_path


def load_checkpoint(
    ckpt_path,
    unet,
    hyper_enc,
    hyper_enc_cor,
    common_prior,
    conditioner,
    entropy_model,
    mask_predictor=None,
    mask_checkpoint=None,
    optimizer=None,
    lr_scheduler=None,
    scaler=None,
    reset_optimizer=False,
):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    unwrap_model(unet).load_state_dict(ckpt["unet_state_dict"])
    unwrap_model(hyper_enc).load_state_dict(ckpt["hyper_enc_state_dict"])
    unwrap_model(hyper_enc_cor).load_state_dict(ckpt["hyper_enc_cor_state_dict"])
    unwrap_model(common_prior).load_state_dict(ckpt["commonG_state_dict"])

    cond = unwrap_model(conditioner)
    if "tcsvt_conditioner_state_dict" in ckpt:
        cond.load_state_dict(ckpt["tcsvt_conditioner_state_dict"], strict=False)
    elif "csifusion_state_dict" in ckpt and "MGF_state_dict" in ckpt:
        cond.category_fusion.load_state_dict(ckpt["csifusion_state_dict"])
        cond.detail_fusion.load_state_dict(ckpt["MGF_state_dict"], strict=False)

    unwrap_model(entropy_model).load_state_dict(ckpt["EM_state_dict"], strict=True)
    if mask_predictor is not None:
        if mask_checkpoint:
            mask_ckpt = torch.load(mask_checkpoint, map_location="cpu")
            mask_state = mask_ckpt["maskP_state_dict"]
        else:
            mask_state = ckpt["maskP_state_dict"]
        unwrap_model(mask_predictor).load_state_dict(mask_state, strict=True)

    epoch = 0
    global_step = 0
    best_metric = -1e9
    if not reset_optimizer:
        if optimizer is not None and "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if lr_scheduler is not None and "lr_scheduler_state_dict" in ckpt:
            lr_scheduler.load_state_dict(ckpt["lr_scheduler_state_dict"])
        if scaler is not None and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        epoch = ckpt.get("epoch", 0)
        global_step = ckpt.get("global_step", 0)
        best_metric = ckpt.get("best_metric", ckpt.get("best_combined_metric", -1e9))
    return epoch, global_step, best_metric, ckpt
