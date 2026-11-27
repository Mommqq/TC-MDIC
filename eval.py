import argparse
import contextlib
import gc
import json
import math
import os
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

import huggingface_hub

if not hasattr(huggingface_hub, "cached_download"):
    huggingface_hub.cached_download = huggingface_hub.hf_hub_download

from diffusers import AutoencoderKL, DDPMScheduler
import numpy as np
from pytorch_msssim import ms_ssim
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor
from torchvision.utils import save_image
from tqdm.auto import tqdm
from transformers import Blip2ForConditionalGeneration, Blip2Processor, CLIPTextModel, CLIPTokenizer

from config import TCMDICConfig
from datasets import PairCityscape, PairKitti
from models.corruption import (
    CompleteEvaluationBatchSampler,
    corrupt_side_information,
    expand_batch_means,
)
from models.entropy_model import LatentTransformer, entropy_bpp_bits
from models.hyper_encoder import HyperEncoder, HyperEncoderCor
from models.object_prior import CommonPrior
from models.pipeline import StableDiffusionPipelineTCMDIC
from models.tc_sig import ConsistencyThreeStateConditioner, gate_text_condition
from models.unet_2d import UNet2DConditionModel
from models.utils import NormFixLPIPS, clean_text_batch, load_checkpoint
from models.visual_supplementation import CSIfusion, MaskGuidedFusionBlock


def _build_dists_metric(device):
    try:
        from piq import DISTS as DISTSMetric
        return DISTSMetric().eval().to(device)
    except Exception:
        from DISTS_pytorch import DISTS as DISTSMetric
        return DISTSMetric().eval().to(device)


def evaluate_model(
    pretrained_model_name_or_path,
    vae,
    hyper_enc,
    hyper_enc_cor,
    common_prior,
    conditioner,
    entropy_model,
    processor,
    blip2,
    text_encoder,
    tokenizer,
    unet,
    dataloader,
    device,
    weight_dtype,
    corruption_mode="identity",
    ablation="none",
    num_inference_steps=10,
    guidance_scale=3.0,
    mask_threshold=0.9,
    max_batches=None,
    save_dir=None,
    revision=None,
    variant=None,
):
    mode_modules = (
        vae,
        hyper_enc,
        hyper_enc_cor,
        unet,
        text_encoder,
        blip2,
        common_prior,
        conditioner,
        entropy_model,
    )
    previous_modes = tuple(m.training for m in mode_modules)

    for module in mode_modules:
        module.eval()

    lpips_vgg = NormFixLPIPS(net="vgg").eval().to(device)
    dists_metric = _build_dists_metric(device)

    pipeline = StableDiffusionPipelineTCMDIC.from_pretrained(
        pretrained_model_name_or_path,
        vae=vae,
        hyper_enc=hyper_enc,
        hyper_enc_cor=hyper_enc_cor,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet,
        scheduler=DDPMScheduler.from_pretrained(pretrained_model_name_or_path, subfolder="scheduler"),
        safety_checker=None,
        feature_extractor=None,
        image_encoder=None,
        requires_safety_checker=False,
        revision=revision,
        variant=variant,
        torch_dtype=weight_dtype,
    )
    pipeline.set_progress_bar_config(disable=True)

    batch_sizes = []
    psnr_list = []
    msssim_list = []
    lpips_list = []
    dists_list = []
    bpp_list = []
    reliability_list = []
    anomaly_rate_list = []
    state_probs = [[], [], []]

    generator = torch.Generator(device=device)
    corruption_generator = torch.Generator().manual_seed(42)

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"Eval ({corruption_mode})")):
            if max_batches is not None and batch_idx >= max_batches:
                break

            img = batch["img"].to(device, dtype=weight_dtype)
            img_cor = batch["cor_img"].to(device, dtype=weight_dtype)
            b, _, h, w = img.shape
            batch_sizes.append(b)
            num_pixels = h * w

            if corruption_mode == "shuffle":
                img_cor = torch.roll(img_cor, shifts=1, dims=0)

            images_denorm = img_cor * 127.5 + 127.5
            inputs = processor(images=images_denorm.float(), return_tensors="pt").to(device)
            generated_ids = blip2.generate(**inputs, max_length=TCMDICConfig.max_number_tokens)
            captions = clean_text_batch(
                [c.strip() for c in processor.batch_decode(generated_ids, skip_special_tokens=True)]
            )

            text_ids = tokenizer(
                captions,
                max_length=tokenizer.model_max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            ).input_ids.to(device)
            text_embeds = text_encoder(text_ids, return_dict=False)[0]

            empty_ids = tokenizer(
                [""] * b,
                max_length=tokenizer.model_max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            ).input_ids.to(device)
            empty_embeds = text_encoder(empty_ids, return_dict=False)[0]

            latents = vae.encode(img).latent_dist.sample() * vae.config.scaling_factor
            latents_cor = vae.encode(img_cor).latent_dist.sample() * vae.config.scaling_factor

            hyper_latent = hyper_enc(latents.to(dtype=next(hyper_enc.parameters()).dtype))
            hyper_latent_cor = hyper_enc_cor(latents_cor.to(dtype=next(hyper_enc_cor.parameters()).dtype))
            z_hat, z_hat_indices = hyper_latent.z_hat, hyper_latent.indices
            z_cor, z_hat_cor = hyper_latent_cor.z, hyper_latent_cor.z_hat

            if corruption_mode in {"global_drop", "local_drop", "local_swap"}:
                neg_cat = torch.roll(z_hat_cor, shifts=1, dims=0) if b > 1 else None
                neg_det = torch.roll(z_cor, shifts=1, dims=0) if b > 1 else None
                corrupted = corrupt_side_information(
                    z_hat_cor,
                    z_cor,
                    corruption_mode,
                    generator=corruption_generator,
                    negative_category=neg_cat,
                    negative_detail=neg_det,
                )
                z_hat_cor = corrupted.category
                z_cor = corrupted.detail

            _, prob_x = entropy_model(z_hat_indices)
            bpp_x = entropy_bpp_bits(prob_x, z_hat_indices, num_pixels)
            bpp_list.append(bpp_x.item())

            if ablation == "no_vmgmts":
                object_prior = torch.ones_like(z_hat_cor[:, :1])
            else:
                object_prior = common_prior(
                    z_hat,
                    z_hat_cor,
                    hard=True,
                    threshold=mask_threshold,
                    deterministic=True,
                ).unsqueeze(1)

            controlled = conditioner(
                z_hat,
                z_hat_cor,
                z_cor,
                object_prior,
                ablation_variant=ablation,
            )

            reliability_list.append(controlled.semantic_gate.float().mean().item())
            anomaly_rate_list.append(controlled.anomaly_mask.float().mean().item())
            mean_states = controlled.state_probabilities.float().mean(dim=(0, 2, 3))
            for idx in range(3):
                state_probs[idx].append(mean_states[idx].item())

            autocast_ctx = (
                torch.autocast(device_type="cuda", dtype=weight_dtype)
                if device.type == "cuda" and weight_dtype != torch.float32
                else contextlib.nullcontext()
            )
            with autocast_ctx:
                prompt_embeds = gate_text_condition(text_embeds, empty_embeds, controlled.text_gate)
                rec_pils = pipeline(
                    None,
                    controlled.category,
                    controlled.detail,
                    height=h,
                    width=w,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    generator=generator,
                    batch_size=b,
                    prompt_embeds=prompt_embeds,
                    negative_prompt_embeds=empty_embeds,
                ).images

            for j in range(b):
                rec_chw = ToTensor()(rec_pils[j]).to(device, dtype=torch.float32)
                gt_chw = ((img[j] + 1.0) / 2.0).to(device, dtype=torch.float32)

                mse = F.mse_loss(gt_chw, rec_chw)
                psnr = -10.0 * torch.log10(mse.clamp_min(1e-12))
                psnr_list.append(psnr.item())

                msssim_val = ms_ssim(
                    gt_chw.unsqueeze(0),
                    rec_chw.unsqueeze(0),
                    data_range=1.0,
                    size_average=True,
                    win_size=7,
                )
                msssim_list.append(msssim_val.item())

                dists_val = dists_metric(gt_chw.unsqueeze(0), rec_chw.unsqueeze(0)).item()
                dists_list.append(dists_val)

                lpips_val = lpips_vgg(
                    (gt_chw * 2.0 - 1.0).unsqueeze(0),
                    (rec_chw * 2.0 - 1.0).unsqueeze(0),
                    normalize=False,
                ).item()
                lpips_list.append(lpips_val)

                if save_dir is not None:
                    sample_idx = int(batch["input_ids"][j])
                    rec_pils[j].save(os.path.join(save_dir, f"{sample_idx:04d}_rec.png"))
                    save_image(gt_chw, os.path.join(save_dir, f"{sample_idx:04d}_gt.png"))

    for values in (bpp_list, reliability_list, anomaly_rate_list, *state_probs):
        expand_batch_means(values, batch_sizes)

    psnr_mean = float(np.mean(psnr_list)) if psnr_list else 0.0
    msssim_mean = float(np.mean(msssim_list)) if msssim_list else 0.0
    lpips_mean = float(np.mean(lpips_list)) if lpips_list else 0.0
    dists_mean = float(np.mean(dists_list)) if dists_list else 0.0
    bpp_mean = float(np.mean(bpp_list)) if bpp_list else 0.0

    metrics = {
        "num_images": len(psnr_list),
        "corruption_mode": corruption_mode,
        "ablation": ablation,
        "num_inference_steps": num_inference_steps,
        "bpp_x": bpp_mean,
        "psnr": psnr_mean,
        "msssim": msssim_mean,
        "lpips": lpips_mean,
        "dists": dists_mean,
        "combined": psnr_mean - 10.0 * (lpips_mean + dists_mean),
        "support_probability": float(np.mean(state_probs[0])) if state_probs[0] else 0.0,
        "unknown_probability": float(np.mean(state_probs[1])) if state_probs[1] else 0.0,
        "conflict_probability": float(np.mean(state_probs[2])) if state_probs[2] else 0.0,
        "mean_reliability": float(np.mean(reliability_list)) if reliability_list else 0.0,
        "anomaly_rate": float(np.mean(anomaly_rate_list)) if anomaly_rate_list else 0.0,
    }

    del pipeline, lpips_vgg, dists_metric
    for module, was_training in zip(mode_modules, previous_modes):
        module.train(was_training)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return metrics


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--dataset", choices=("KITTI_Stereo", "KITTI_General", "Cityscape"), default="KITTI_Stereo")
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output_dir", type=str, default="eval_outputs")
    parser.add_argument("--target_rate", type=float, default=TCMDICConfig.target_rate)
    parser.add_argument("--side_codebook_size", type=int, default=None)
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--mixed_precision", choices=("no", "fp16", "bf16"), default="bf16")
    parser.add_argument(
        "--corruption_mode",
        choices=("identity", "shuffle", "global_drop", "local_drop", "local_swap"),
        default="identity",
    )
    parser.add_argument(
        "--ablation",
        choices=ConsistencyThreeStateConditioner.ABLATIONS,
        default="none",
    )
    parser.add_argument("--reliability_threshold", type=float, default=TCMDICConfig.reliability_threshold)
    parser.add_argument("--unknown_usage", type=float, default=TCMDICConfig.unknown_usage)
    parser.add_argument("--side_key_threshold", type=float, default=TCMDICConfig.side_key_threshold)
    parser.add_argument("--num_inference_steps", type=int, default=TCMDICConfig.num_inference_steps)
    parser.add_argument("--guidance_scale", type=float, default=TCMDICConfig.guidance_scale)
    parser.add_argument("--blip_model", type=str, default=TCMDICConfig.blip_model)
    parser.add_argument("--vae_slicing", action="store_true")
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument("--save_reconstructions", action="store_true")
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--variant", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight_dtype = (
        torch.bfloat16
        if args.mixed_precision == "bf16"
        else torch.float16
        if args.mixed_precision == "fp16"
        else torch.float32
    )

    cfg_ss, cfg_cs = TCMDICConfig.rate_cfg[args.target_rate]
    cfg_ss_cor, cfg_cs_cor = TCMDICConfig.rate_cfg_cor[TCMDICConfig.target_rate_cor]
    if args.side_codebook_size is not None:
        cfg_cs_cor = args.side_codebook_size

    tokenizer = CLIPTokenizer.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer", revision=args.revision)
    text_encoder = CLIPTextModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="text_encoder", revision=args.revision, variant=args.variant)
    vae = AutoencoderKL.from_pretrained(args.pretrained_model_name_or_path, subfolder="vae", revision=args.revision, variant=args.variant)
    if args.vae_slicing:
        vae.enable_slicing()
    unet = UNet2DConditionModel.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="unet",
        revision=args.revision,
        low_cpu_mem_usage=False,
        device_map=None,
    )
    processor = Blip2Processor.from_pretrained(args.blip_model)
    blip2 = Blip2ForConditionalGeneration.from_pretrained(args.blip_model)

    hyper_enc = HyperEncoder(cfg_ss=cfg_ss, cfg_cs=cfg_cs)
    hyper_enc_cor = HyperEncoderCor(cfg_ss=cfg_ss_cor, cfg_cs=cfg_cs_cor)
    entropy_model = LatentTransformer(latent_shape=(4, cfg_ss // 4, cfg_ss // 2), codebook_bits=int(math.log2(cfg_cs)))
    common_prior = CommonPrior(in_channels=320)
    conditioner = ConsistencyThreeStateConditioner(
        CSIfusion(),
        MaskGuidedFusionBlock(),
        rejection_threshold=args.reliability_threshold,
        unknown_usage=args.unknown_usage,
        side_key_threshold=args.side_key_threshold,
    )

    _, _, _, ckpt = load_checkpoint(
        args.checkpoint,
        unet,
        hyper_enc,
        hyper_enc_cor,
        common_prior,
        conditioner,
        entropy_model,
        reset_optimizer=True,
    )
    freeze_ema = bool(ckpt.get("codebook_ema_frozen", True))
    exclude_inactive = bool(ckpt.get("inactive_vq_codes_excluded", True))
    for enc in (hyper_enc, hyper_enc_cor):
        enc.freeze_codebook_ema = freeze_ema
        enc.exclude_inactive_vq_codes = exclude_inactive

    text_encoder.to(device, dtype=weight_dtype)
    vae.to(device, dtype=weight_dtype)
    blip2.to(device, dtype=weight_dtype)
    unet.to(device)
    hyper_enc.to(device)
    hyper_enc_cor.to(device)
    common_prior.to(device)
    conditioner.to(device)
    entropy_model.to(device)

    resize = (args.resolution, args.resolution * 2)
    if args.dataset in {"KITTI_Stereo", "KITTI_General"}:
        dataset = PairKitti(path=args.dataset_path, set_type=args.split, stereo=(args.dataset == "KITTI_Stereo"), resize=resize)
    else:
        dataset = PairCityscape(path=args.dataset_path, set_type=args.split, resize=resize)

    batch_sampler = CompleteEvaluationBatchSampler(
        range(len(dataset)),
        args.batch_size,
        require_pairs=(args.corruption_mode == "shuffle"),
    )
    dataloader = DataLoader(dataset, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=True)

    save_dir = os.path.join(args.output_dir, "reconstructions") if args.save_reconstructions else None
    metrics = evaluate_model(
        pretrained_model_name_or_path=args.pretrained_model_name_or_path,
        vae=vae,
        hyper_enc=hyper_enc,
        hyper_enc_cor=hyper_enc_cor,
        common_prior=common_prior,
        conditioner=conditioner,
        entropy_model=entropy_model,
        processor=processor,
        blip2=blip2,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet,
        dataloader=dataloader,
        device=device,
        weight_dtype=weight_dtype,
        corruption_mode=args.corruption_mode,
        ablation=args.ablation,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        max_batches=args.max_batches,
        save_dir=save_dir,
        revision=args.revision,
        variant=args.variant,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = Path(args.output_dir) / f"metrics_{args.corruption_mode}.json"
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
