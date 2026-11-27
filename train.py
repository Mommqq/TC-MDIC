import argparse
import contextlib
import json
import logging
import math
import os
import random

os.environ.setdefault("USE_TF", "0")

import huggingface_hub

if not hasattr(huggingface_hub, "cached_download"):
    huggingface_hub.cached_download = huggingface_hub.hf_hub_download

from diffusers import AutoencoderKL, DDPMScheduler
from diffusers.optimization import get_scheduler
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from tqdm.auto import tqdm
from transformers import Blip2ForConditionalGeneration, Blip2Processor, CLIPTextModel, CLIPTokenizer
from transformers.optimization import Adafactor

from config import TCMDICConfig
from datasets import PairCityscape, PairKitti
from eval import evaluate_model
from models.corruption import (
    CONFLICT,
    batched_stereo_teacher,
    corrupt_side_information,
    negative_indices,
    sample_si_condition,
)
from models.entropy_model import LatentTransformer, entropy_bpp_bits, entropy_rate_nats
from models.hyper_encoder import HyperEncoder, HyperEncoderCor
from models.object_prior import (
    CommonPrior,
    MaskedObjectPredictor,
    configure_city_auxiliary_head,
    mask_objects_in_sentences,
)
from models.rdvq_rate import rdvq_rate_nats, target_bpp_penalty
from models.tc_sig import (
    ConsistencyThreeStateConditioner,
    corruption_supervision,
    gate_text_condition,
    stereo_pseudo_matches,
    supervised_matching_loss,
    supervised_state_loss,
)
from models.unet_2d import UNet2DConditionModel
from models.utils import clean_text_batch, load_checkpoint, prob_mask_like, save_checkpoint, unwrap_model
from models.visual_supplementation import CSIfusion, MaskGuidedFusionBlock

logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)
logger = logging.getLogger(__name__)


def setup_ddp(ddp_flag):
    env_has = "RANK" in os.environ and "WORLD_SIZE" in os.environ and "LOCAL_RANK" in os.environ
    is_ddp = ddp_flag or env_has
    if not is_ddp:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        return False, 0, 1, True, device
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if torch.cuda.is_available():
        backend = "nccl"
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        backend = "gloo"
        device = torch.device("cpu")
    dist.init_process_group(backend=backend, init_method="env://")
    return True, local_rank, world_size, rank == 0, device


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    parser.add_argument("--dataset", choices=("KITTI_Stereo", "KITTI_General", "Cityscape"), default="KITTI_Stereo")
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs/tc_mdic")
    parser.add_argument("--target_rate", type=float, default=TCMDICConfig.target_rate)
    parser.add_argument("--side_codebook_size", type=int, default=None)
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--train_batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=2)
    parser.add_argument("--num_train_epochs", type=int, default=100)
    parser.add_argument("--max_train_steps", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--backbone_learning_rate", type=float, default=TCMDICConfig.backbone_lr)
    parser.add_argument("--learning_rate", type=float, default=TCMDICConfig.controller_lr)
    parser.add_argument("--lr_scheduler", type=str, default="constant")
    parser.add_argument("--lr_warmup_steps", type=int, default=0)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--use_adafactor", action="store_true")
    parser.add_argument("--mixed_precision", choices=("no", "fp16", "bf16"), default="bf16")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--rate_loss_weight", type=float, default=TCMDICConfig.rate_loss_weight)
    parser.add_argument("--mask_loss_weight", type=float, default=TCMDICConfig.mask_loss_weight)
    parser.add_argument("--state_loss_weight", type=float, default=TCMDICConfig.state_loss_weight)
    parser.add_argument("--match_loss_weight", type=float, default=TCMDICConfig.match_loss_weight)
    parser.add_argument("--support_class_weight", type=float, default=TCMDICConfig.support_class_weight)
    parser.add_argument("--reliability_threshold", type=float, default=TCMDICConfig.reliability_threshold)
    parser.add_argument("--unknown_usage", type=float, default=TCMDICConfig.unknown_usage)
    parser.add_argument("--side_key_threshold", type=float, default=TCMDICConfig.side_key_threshold)
    parser.add_argument("--rdvq_temperature", type=float, default=TCMDICConfig.rdvq_temperature)
    parser.add_argument("--use_rdvq_rate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--target_bpp", type=float, default=None)
    parser.add_argument("--target_bpp_loss_weight", type=float, default=0.0)
    parser.add_argument("--include_local_corruptions", action="store_true")
    parser.add_argument(
        "--ablation",
        choices=ConsistencyThreeStateConditioner.ABLATIONS,
        default="none",
    )
    parser.add_argument("--freeze_codebook_ema", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--exclude_inactive_vq_codes", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--legacy_15_class_vocab", action="store_true")
    parser.add_argument("--num_inference_steps", type=int, default=TCMDICConfig.num_inference_steps)
    parser.add_argument("--blip_model", type=str, default=TCMDICConfig.blip_model)
    parser.add_argument("--vae_slicing", action="store_true")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--mask_checkpoint", type=str, default=None)
    parser.add_argument("--reset_optimizer", action="store_true")
    parser.add_argument("--checkpointing_steps", type=int, default=500)
    parser.add_argument("--validation_frequency", type=int, default=1)
    parser.add_argument("--max_validation_batches", type=int, default=None)
    parser.add_argument("--dataloader_num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=TCMDICConfig.random_seed)
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--variant", type=str, default=None)
    parser.add_argument("--ddp", action="store_true")
    return parser.parse_args()


def _select_vocab(dataset_name, legacy_15):
    if dataset_name in {"KITTI_Stereo", "KITTI_General"}:
        return TCMDICConfig.kitti_vocab_15 if legacy_15 else TCMDICConfig.kitti_vocab
    return TCMDICConfig.cityscapes_vocab


def main():
    args = parse_args()

    is_ddp, local_rank, world_size, is_main, device = setup_ddp(args.ddp)
    if is_main:
        os.makedirs(args.output_dir, exist_ok=True)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    weight_dtype = (
        torch.bfloat16
        if args.mixed_precision == "bf16"
        else torch.float16
        if args.mixed_precision == "fp16"
        else torch.float32
    )
    scaler = torch.cuda.amp.GradScaler() if args.mixed_precision == "fp16" and device.type == "cuda" else None

    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
    noise_scheduler.register_to_config(prediction_type=TCMDICConfig.prediction_type)

    tokenizer = CLIPTokenizer.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer", revision=args.revision)
    text_encoder = CLIPTextModel.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="text_encoder",
        revision=args.revision,
        variant=args.variant,
    )
    vae = AutoencoderKL.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="vae",
        revision=args.revision,
        variant=args.variant,
    )
    if args.vae_slicing:
        vae.enable_slicing()
    processor = Blip2Processor.from_pretrained(args.blip_model)
    blip2 = Blip2ForConditionalGeneration.from_pretrained(args.blip_model)

    unet = UNet2DConditionModel.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="unet",
        revision=args.revision,
        low_cpu_mem_usage=False,
        device_map=None,
    )
    unet.conv_in.weight.requires_grad = False
    unet.conv_in.bias.requires_grad = False
    nn.init.kaiming_normal_(unet.conv_in_extended.weight, a=0.2)
    nn.init.zeros_(unet.conv_in_extended.bias)

    cfg_ss, cfg_cs = TCMDICConfig.rate_cfg[args.target_rate]
    cfg_ss_cor, cfg_cs_cor = TCMDICConfig.rate_cfg_cor[TCMDICConfig.target_rate_cor]
    if args.side_codebook_size is not None:
        cfg_cs_cor = args.side_codebook_size

    hyper_enc = HyperEncoder(cfg_ss=cfg_ss, cfg_cs=cfg_cs)
    hyper_enc_cor = HyperEncoderCor(cfg_ss=cfg_ss_cor, cfg_cs=cfg_cs_cor)
    entropy_model = LatentTransformer(
        latent_shape=(4, cfg_ss // 4, cfg_ss // 2),
        codebook_bits=int(math.log2(cfg_cs)),
    )
    common_prior = CommonPrior(
        in_channels=320,
        tau_init=TCMDICConfig.mask_tau_init,
        tau_min=TCMDICConfig.mask_tau_min,
        anneal_rate=TCMDICConfig.mask_tau_decay,
    )
    csifusion = CSIfusion()
    detail_fusion = MaskGuidedFusionBlock()
    conditioner = ConsistencyThreeStateConditioner(
        csifusion,
        detail_fusion,
        rejection_threshold=args.reliability_threshold,
        unknown_usage=args.unknown_usage,
        side_key_threshold=args.side_key_threshold,
    )

    vocab = _select_vocab(args.dataset, args.legacy_15_class_vocab)
    mask_predictor = MaskedObjectPredictor(tokenizer, text_encoder, vocab=vocab)
    configure_city_auxiliary_head(mask_predictor, args.dataset)

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    blip2.requires_grad_(False)

    if args.ablation == "no_vmgmts":
        common_prior.requires_grad_(False)
        mask_predictor.requires_grad_(False)
        common_prior.eval()
        mask_predictor.eval()
    elif args.ablation == "no_g2":
        conditioner.detail_fusion.requires_grad_(False)
        conditioner.detail_fusion.eval()
    elif args.ablation == "no_tcsig":
        conditioner.estimator.requires_grad_(False)
        conditioner.state_head.requires_grad_(False)
        conditioner.estimator.eval()
        conditioner.state_head.eval()

    for enc in (hyper_enc, hyper_enc_cor):
        enc.freeze_codebook_ema = args.freeze_codebook_ema
        enc.exclude_inactive_vq_codes = args.exclude_inactive_vq_codes and args.freeze_codebook_ema

    if args.gradient_checkpointing:
        unet.enable_gradient_checkpointing()

    controller_params = [
        p for name, p in conditioner.named_parameters()
        if p.requires_grad and not name.startswith(("category_fusion.", "detail_fusion."))
    ]
    backbone_params = [
        p for p in (
            list(unet.parameters())
            + list(hyper_enc.parameters())
            + list(hyper_enc_cor.parameters())
            + list(csifusion.parameters())
            + list(detail_fusion.parameters())
            + list(common_prior.parameters())
            + list(entropy_model.parameters())
            + list(mask_predictor.parameters())
        )
        if p.requires_grad
    ]
    trainable_params = backbone_params + controller_params
    param_groups = [
        {"params": backbone_params, "lr": args.backbone_learning_rate},
        {"params": controller_params, "lr": args.learning_rate},
    ]

    if args.use_adafactor:
        optimizer = Adafactor(
            param_groups,
            lr=args.learning_rate,
            scale_parameter=False,
            relative_step=False,
            warmup_init=False,
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    resize = (args.resolution, args.resolution * 2)
    if args.dataset in {"KITTI_Stereo", "KITTI_General"}:
        stereo = args.dataset == "KITTI_Stereo"
        train_dataset = PairKitti(args.dataset_path, set_type="train", stereo=stereo, resize=resize, random_flip=False)
        val_dataset = PairKitti(args.dataset_path, set_type="val", stereo=stereo, resize=resize, random_flip=False)
    else:
        train_dataset = PairCityscape(args.dataset_path, set_type="train", resize=resize, random_flip=False)
        val_dataset = PairCityscape(args.dataset_path, set_type="val", resize=resize, random_flip=False)

    train_sampler = DistributedSampler(train_dataset) if is_ddp else None
    train_dataloader = DataLoader(
        train_dataset,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        batch_size=args.train_batch_size,
        num_workers=args.dataloader_num_workers,
        pin_memory=True,
    )
    val_dataloader = DataLoader(
        val_dataset,
        shuffle=False,
        batch_size=args.eval_batch_size,
        num_workers=args.dataloader_num_workers,
        pin_memory=True,
    )

    steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    total_steps = args.max_train_steps or (args.num_train_epochs * steps_per_epoch)
    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps,
        num_training_steps=total_steps,
    )

    text_encoder.to(device, dtype=weight_dtype)
    vae.to(device, dtype=weight_dtype)
    blip2.to(device, dtype=weight_dtype)
    unet.to(device)
    hyper_enc.to(device)
    hyper_enc_cor.to(device)
    common_prior.to(device)
    conditioner.to(device)
    entropy_model.to(device)
    mask_predictor.to(device)

    first_epoch = 0
    global_step = 0
    best_metric = -1e9
    if args.resume_from_checkpoint:
        first_epoch, global_step, best_metric, _ = load_checkpoint(
            args.resume_from_checkpoint,
            unet,
            hyper_enc,
            hyper_enc_cor,
            common_prior,
            conditioner,
            entropy_model,
            mask_predictor=mask_predictor,
            mask_checkpoint=args.mask_checkpoint,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            scaler=scaler,
            reset_optimizer=args.reset_optimizer,
        )

    if is_ddp:
        ddp_kwargs = dict(device_ids=[local_rank] if device.type == "cuda" else None, find_unused_parameters=True)
        unet = DDP(unet, **ddp_kwargs)
        hyper_enc = DDP(hyper_enc, **ddp_kwargs)
        hyper_enc_cor = DDP(hyper_enc_cor, **ddp_kwargs)
        conditioner = DDP(conditioner, **ddp_kwargs)
        entropy_model = DDP(entropy_model, **ddp_kwargs)
        if args.ablation != "no_vmgmts":
            common_prior = DDP(common_prior, **ddp_kwargs)

    stereo_teacher_cache = {}
    neg_side_image = None
    neg_side_text = None
    neg_side_id = None
    neg_side_cat = None
    neg_side_det = None
    neg_feat_id = None

    try:
        for epoch in range(first_epoch, args.num_train_epochs):
            if is_ddp:
                train_sampler.set_epoch(epoch)
            progress = tqdm(
                total=len(train_dataloader),
                desc=f"Epoch {epoch + 1}/{args.num_train_epochs}",
                disable=not is_main,
            )
            optimizer.zero_grad()

            for step, batch in enumerate(train_dataloader):
                img = batch["img"].to(device)
                cor_img = batch["cor_img"].to(device)
                b, _, h, w = img.shape
                num_pixels = h * w
                current_ids = tuple(batch["input_ids"].reshape(-1).tolist())

                images_denorm = cor_img * 127.5 + 127.5
                inputs = processor(images=images_denorm.float(), return_tensors="pt").to(device)
                with torch.no_grad():
                    generated_ids = blip2.generate(**inputs, max_length=TCMDICConfig.max_number_tokens)
                generated_text = clean_text_batch(processor.batch_decode(generated_ids, skip_special_tokens=True))

                corruption_mode = sample_si_condition(
                    global_step,
                    include_local=args.include_local_corruptions,
                )
                if corruption_mode == "shuffle":
                    idx = negative_indices(current_ids, neg_side_id) if neg_side_image is not None else None
                    if idx is None:
                        corruption_mode = "global_drop" if neg_side_image is not None else "identity"
                    else:
                        matched_neg_img = neg_side_image[idx]
                        matched_neg_text = [neg_side_text[i] for i in idx]

                matched_neg_cat = None
                matched_neg_det = None
                if neg_side_cat is not None:
                    f_idx = negative_indices(current_ids, neg_feat_id)
                    if f_idx is None:
                        if corruption_mode == "local_swap":
                            corruption_mode = "local_drop"
                    else:
                        matched_neg_cat = neg_side_cat[f_idx]
                        matched_neg_det = neg_side_det[f_idx]

                conditioning_text = matched_neg_text if corruption_mode == "shuffle" else generated_text
                side_image_for_encoding = matched_neg_img if corruption_mode == "shuffle" else cor_img

                tokenized_captions = torch.stack([
                    tokenizer(
                        caption,
                        max_length=tokenizer.model_max_length,
                        padding="max_length",
                        truncation=True,
                        return_tensors="pt",
                    ).input_ids[0]
                    for caption in conditioning_text
                ]).to(device)

                empty_ids = tokenizer(
                    [""] * b,
                    max_length=tokenizer.model_max_length,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                ).input_ids.to(device)

                if TCMDICConfig.cond_drop_prob > 0.0:
                    keep_mask = prob_mask_like((b, 1), 1.0 - TCMDICConfig.cond_drop_prob, device=device)
                    tokenized_captions = torch.where(keep_mask, tokenized_captions, empty_ids)

                with torch.no_grad():
                    text_embeds = text_encoder(tokenized_captions, return_dict=False)[0]
                    empty_embeds = text_encoder(empty_ids, return_dict=False)[0]
                    latents = vae.encode(img.to(dtype=weight_dtype)).latent_dist.sample() * vae.config.scaling_factor
                    latents_cor = (
                        vae.encode(side_image_for_encoding.to(dtype=weight_dtype)).latent_dist.sample()
                        * vae.config.scaling_factor
                    )

                hyper_latent = hyper_enc(latents.to(dtype=next(hyper_enc.parameters()).dtype))
                hyper_latent_cor = hyper_enc_cor(latents_cor.to(dtype=next(hyper_enc_cor.parameters()).dtype))
                z_hat, z_hat_indices = hyper_latent.z_hat, hyper_latent.indices
                clean_side_cat, clean_side_det = hyper_latent_cor.z_hat, hyper_latent_cor.z

                if args.use_rdvq_rate:
                    rate_x_nats, rate_logits, _ = rdvq_rate_nats(
                        unwrap_model(entropy_model),
                        unwrap_model(hyper_enc),
                        hyper_latent,
                        num_pixels,
                        temperature=args.rdvq_temperature,
                        soft_context=True,
                    )
                    bpp_x = entropy_bpp_bits(rate_logits.float().softmax(dim=-1), z_hat_indices, num_pixels)
                else:
                    _, prob_x = entropy_model(z_hat_indices)
                    rate_x_nats = entropy_rate_nats(prob_x, z_hat_indices, num_pixels)
                    bpp_x = entropy_bpp_bits(prob_x, z_hat_indices, num_pixels)

                visual_mode = "identity" if corruption_mode == "shuffle" else corruption_mode
                corrupted = corrupt_side_information(
                    clean_side_cat,
                    clean_side_det,
                    visual_mode,
                    negative_category=matched_neg_cat,
                    negative_detail=matched_neg_det,
                )
                z_hat_cor = corrupted.category
                z_cor = corrupted.detail
                state_labels = corrupted.state_labels
                if corruption_mode == "shuffle":
                    state_labels = torch.full_like(state_labels, CONFLICT)

                if corruption_mode != "shuffle":
                    neg_side_cat = clean_side_cat.detach()
                    neg_side_det = clean_side_det.detach()
                    neg_feat_id = current_ids
                neg_side_image = cor_img.detach()
                neg_side_text = list(generated_text)
                neg_side_id = current_ids

                if args.ablation == "no_vmgmts":
                    loss_mask = z_hat.new_zeros(())
                    controller_prior = torch.ones_like(z_hat_cor[:, :1])
                else:
                    if corruption_mode == "identity":
                        soft_mask = common_prior(z_hat, z_hat_cor, hard=False)
                        masked_sentences, mask_labels = mask_objects_in_sentences(generated_text, vocab)
                        loss_mask, _, _ = mask_predictor(masked_sentences, soft_mask, mask_labels)
                    else:
                        loss_mask = z_hat.new_zeros(())
                    with torch.no_grad():
                        controller_prior = common_prior(
                            z_hat,
                            z_hat_cor,
                            hard=True,
                            threshold=TCMDICConfig.mask_threshold,
                            deterministic=True,
                        ).unsqueeze(1)

                controlled = conditioner(
                    z_hat,
                    z_hat_cor,
                    z_cor,
                    controller_prior,
                    ablation_variant=args.ablation,
                )

                if args.ablation == "no_tcsig":
                    loss_state = z_hat.new_zeros(())
                    loss_match = z_hat.new_zeros(())
                else:
                    grid = hyper_latent.z_hat.shape[-2:]
                    if corruption_mode in {"shuffle", "global_drop"}:
                        teacher_f = torch.full((b, grid[0] * grid[1]), -100, dtype=torch.long, device=device)
                        teacher_r = torch.full(
                            (b, z_hat_cor.shape[-2] * z_hat_cor.shape[-1]),
                            -100,
                            dtype=torch.long,
                            device=device,
                        )
                    else:
                        teacher_f, teacher_r = batched_stereo_teacher(
                            batch,
                            grid,
                            z_hat_cor.shape[-2:],
                            stereo_teacher_cache,
                            stereo_pseudo_matches,
                            device,
                        )
                    teacher_f, teacher_r, target_states = corruption_supervision(
                        teacher_f,
                        teacher_r,
                        state_labels,
                        corruption_mode,
                        grid,
                    )
                    loss_state = supervised_state_loss(
                        controlled.state_logits,
                        target_states,
                        support_cost=args.support_class_weight,
                    )
                    loss_match = supervised_matching_loss(
                        controlled.forward_log_assignment,
                        controlled.reverse_log_assignment,
                        teacher_f,
                        teacher_r,
                    )

                noise = torch.randn_like(latents)
                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (b,), device=device).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                target = noise_scheduler.get_velocity(latents, noise, timesteps)
                encoder_hidden_states = gate_text_condition(text_embeds, empty_embeds, controlled.text_gate)

                autocast_ctx = (
                    torch.autocast(device_type="cuda", dtype=weight_dtype)
                    if device.type == "cuda" and weight_dtype != torch.float32
                    else contextlib.nullcontext()
                )
                with autocast_ctx:
                    model_pred = unet(
                        noisy_latents,
                        timesteps,
                        encoder_hidden_states,
                        controlled.category,
                        controlled.detail,
                        return_dict=False,
                    )[0]
                    loss_diff = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
                    rate_target_loss = target_bpp_penalty(bpp_x, args.target_bpp, args.target_bpp_loss_weight)
                    loss = (
                        loss_diff
                        + args.rate_loss_weight * rate_x_nats
                        + args.mask_loss_weight * loss_mask
                        + args.state_loss_weight * loss_state
                        + args.match_loss_weight * loss_match
                        + rate_target_loss
                    )

                loss_scaled = loss / args.gradient_accumulation_steps
                if scaler is not None:
                    scaler.scale(loss_scaled).backward()
                else:
                    loss_scaled.backward()

                if (step + 1) % args.gradient_accumulation_steps == 0 or (step + 1) == len(train_dataloader):
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                        optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                    if is_main and global_step % args.checkpointing_steps == 0:
                        save_checkpoint(
                            args.output_dir,
                            epoch + 1,
                            global_step,
                            best_metric,
                            unet,
                            hyper_enc,
                            hyper_enc_cor,
                            common_prior,
                            conditioner,
                            entropy_model,
                            mask_predictor,
                            optimizer=optimizer,
                            lr_scheduler=lr_scheduler,
                            scaler=scaler,
                        )

                progress.update(1)
                progress.set_postfix(
                    loss=f"{loss.item():.4f}",
                    diff=f"{loss_diff.item():.4f}",
                    bpp=f"{bpp_x.item():.4f}",
                    state=f"{loss_state.item():.4f}",
                    match=f"{loss_match.item():.4f}",
                    mode=corruption_mode,
                )

                if args.max_train_steps is not None and global_step >= args.max_train_steps:
                    break

            progress.close()
            unwrap_model(common_prior).anneal_tau()

            if is_main and ((epoch + 1) % args.validation_frequency == 0 or epoch == args.num_train_epochs - 1):
                val_metrics = evaluate_model(
                    pretrained_model_name_or_path=args.pretrained_model_name_or_path,
                    vae=vae,
                    hyper_enc=unwrap_model(hyper_enc),
                    hyper_enc_cor=unwrap_model(hyper_enc_cor),
                    common_prior=unwrap_model(common_prior),
                    conditioner=unwrap_model(conditioner),
                    entropy_model=unwrap_model(entropy_model),
                    processor=processor,
                    blip2=blip2,
                    text_encoder=text_encoder,
                    tokenizer=tokenizer,
                    unet=unwrap_model(unet),
                    dataloader=val_dataloader,
                    device=device,
                    weight_dtype=weight_dtype,
                    corruption_mode="identity",
                    ablation=args.ablation,
                    num_inference_steps=args.num_inference_steps,
                    max_batches=args.max_validation_batches,
                    revision=args.revision,
                    variant=args.variant,
                )
                logger.info("Epoch %d Validation: %s", epoch + 1, json.dumps(val_metrics))
                with open(os.path.join(args.output_dir, "val_metrics.jsonl"), "a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"epoch": epoch + 1, "step": global_step, **val_metrics}) + "\n")
                if val_metrics["combined"] > best_metric:
                    best_metric = val_metrics["combined"]
                    save_checkpoint(
                        args.output_dir,
                        epoch + 1,
                        global_step,
                        best_metric,
                        unet,
                        hyper_enc,
                        hyper_enc_cor,
                        common_prior,
                        conditioner,
                        entropy_model,
                        mask_predictor,
                        optimizer=optimizer,
                        lr_scheduler=lr_scheduler,
                        scaler=scaler,
                        filename="best_checkpoint.pt",
                    )

            if args.max_train_steps is not None and global_step >= args.max_train_steps:
                break
    finally:
        cleanup_ddp()


if __name__ == "__main__":
    main()
