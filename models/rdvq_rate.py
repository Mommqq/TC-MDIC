import math

import torch
from torch import Tensor
import torch.nn.functional as F


def compute_entropy_loss(
    affinity,
    loss_type="softmax",
    temperature=0.01,
    cd_entropy_estnet=None,
    quant=None,
    training=False,
    updated_num_patches=None,
    get_cd_loss=False,
    mask_padded=None,
):
    flat_affinity = affinity.reshape(-1, affinity.shape[-1])
    flat_affinity = flat_affinity / temperature
    probs = F.softmax(flat_affinity, dim=-1)
    log_probs = F.log_softmax(flat_affinity + 1e-5, dim=-1) / math.log(2.0)
    target_probs = probs
    sample_entropy = -torch.mean(torch.sum(target_probs * log_probs, dim=-1))
    avg_probs = torch.mean(target_probs, dim=0)
    avg_entropy = -torch.mean(torch.sum(avg_probs * torch.log(avg_probs + 1e-6) / math.log(2.0), dim=-1))
    one_hot_gt = F.one_hot(flat_affinity.argmax(dim=-1), num_classes=affinity.shape[-1])
    one_hot_sample_entropy = -torch.mean(torch.sum(one_hot_gt * log_probs, dim=-1))

    if cd_entropy_estnet is not None and get_cd_loss:
        gt_index = probs if training else affinity.argmax(dim=-1)
        cd_entropy, logits = cd_entropy_estnet(
            quant=quant,
            gt_index=gt_index,
            updated_shape=updated_num_patches,
        )
        if isinstance(cd_entropy, torch.Tensor):
            num_points = 1
            for dim in cd_entropy.shape:
                num_points = num_points * dim
            if mask_padded is not None:
                cd_entropy = cd_entropy * (1 - mask_padded)
            cd_entropy = cd_entropy.sum()
        elif isinstance(cd_entropy, dict):
            num_points = sum(pn[0] * pn[1] for pn in updated_num_patches)
            cd_entropy = sum(item for _, item in cd_entropy.items())
    else:
        cd_entropy = 0.0
        num_points = 1
        logits = None

    loss = cd_entropy / num_points
    return loss, sample_entropy, avg_entropy, one_hot_sample_entropy, cd_entropy, logits


def affinity_for_native_vq(encoder, hyper_output, entropy_model):
    quantizer = encoder.quantizer
    tokens = hyper_output.z.flatten(2).transpose(1, 2)
    projected = F.normalize(quantizer.project_in(tokens.float()).float(), dim=-1)
    book = quantizer._codebook.embed[0].detach().float()
    valid = book.norm(dim=-1) > 1e-8
    vocab = entropy_model.linear.out_features
    book, valid = book[:vocab], valid[:vocab]
    normalized = F.normalize(book, dim=-1)
    affinity = 2.0 * (projected @ normalized.T) - 2.0
    return affinity.masked_fill(~valid[None, None, :], -1e4)


def forward_embedding_context(em, embedded):
    batch, length, _ = embedded.shape
    start_id = torch.full(
        (batch, 1),
        em.linear.out_features,
        dtype=torch.long,
        device=embedded.device,
    )
    start = em.embedding(start_id)
    sequence = torch.cat((start, embedded), dim=1)
    out = em.encoder(sequence)
    mask = torch.triu(
        torch.ones(length + 1, length + 1, device=out.device, dtype=torch.bool),
        diagonal=1,
    )
    for block in em.blocks:
        out = block(out, mask)
    return em.linear(out[:, :-1])


class EntropyCallback:
    def __init__(self, em):
        self.em = em

    def __call__(self, quant, gt_index, updated_shape=None):
        logits = forward_embedding_context(self.em, quant)
        target = gt_index.reshape_as(logits)
        bits = -(target * logits.float().log_softmax(-1)).sum(-1) / math.log(2.0)
        return bits, logits


def rdvq_rate_nats(em, encoder, hyper_output, num_pixels, temperature=0.1, soft_context=True):
    ids = hyper_output.indices.flatten(1)
    with torch.autocast(device_type=hyper_output.z.device.type, enabled=False):
        affinity = affinity_for_native_vq(encoder, hyper_output, em)
        soft = (affinity / temperature).softmax(-1)
        hard_embedding = em.embedding(ids)
        if soft_context:
            soft_embedding = soft @ em.embedding.emb.weight[:-1].detach()
            context = hard_embedding + (soft_embedding - soft_embedding.detach())
        else:
            context = hard_embedding
        _, _, _, _, total_bits, logits = compute_entropy_loss(
            affinity.clone(),
            temperature=temperature,
            cd_entropy_estnet=EntropyCallback(em),
            quant=context,
            training=True,
            get_cd_loss=True,
        )
        batch = ids.shape[0]
        rate = total_bits * math.log(2.0) / (batch * num_pixels)
        hard_nats = -logits.float().log_softmax(-1).gather(-1, ids[..., None]).sum() / (batch * num_pixels)
        stats = {
            "soft_rate_nats": float(rate.detach()),
            "hard_rate_nats": float(hard_nats.detach()),
            "soft_hard_gap_nats": float((rate - hard_nats).detach()),
            "assignment_entropy_bits": float((-(soft * soft.clamp_min(1e-30).log2()).sum(-1).mean()).detach()),
        }
    return rate, logits, stats


def target_bpp_penalty(rate_bpp: Tensor, target_bpp: float | None, weight: float) -> Tensor:
    if target_bpp is None or weight == 0:
        return rate_bpp.new_zeros(())
    return weight * (rate_bpp - target_bpp).square()
