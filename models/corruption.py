from dataclasses import dataclass
import math
import random
from typing import Optional

import torch
from torch import Tensor


SUPPORT = 0
UNKNOWN = 1
CONFLICT = 2


@dataclass
class CorruptedSideInformation:
    category: Tensor
    detail: Tensor
    state_labels: Tensor


def sample_si_condition(step: int, include_local: bool = False, rng=None) -> str:
    bucket = step % 3
    if bucket == 0:
        return "identity"
    picker = random if rng is None else rng
    if bucket == 1:
        return picker.choice(("shuffle", "local_swap")) if include_local else "shuffle"
    return picker.choice(("global_drop", "local_drop")) if include_local else "global_drop"


def corrupt_side_information(
    category: Tensor,
    detail: Tensor,
    mode: str,
    generator: Optional[torch.Generator] = None,
    negative_category: Optional[Tensor] = None,
    negative_detail: Optional[Tensor] = None,
) -> CorruptedSideInformation:
    batch, _, height, width = category.shape
    labels = torch.full((batch, height, width), SUPPORT, dtype=torch.long, device=category.device)

    if mode == "identity":
        return CorruptedSideInformation(category, detail, labels)

    if mode == "global_drop":
        labels.fill_(UNKNOWN)
        return CorruptedSideInformation(
            torch.zeros_like(category),
            torch.zeros_like(detail),
            labels,
        )

    if negative_category is not None:
        mismatched_category = negative_category.to(category)
        mismatched_detail = negative_detail.to(detail)
    else:
        permutation = torch.roll(torch.arange(batch, device=category.device), shifts=1)
        mismatched_category = category[permutation] if batch > 1 else category.flip(-1)
        mismatched_detail = detail[permutation] if batch > 1 else detail.flip(-1)

    if mode == "shuffle":
        labels.fill_(CONFLICT)
        return CorruptedSideInformation(mismatched_category, mismatched_detail, labels)

    min_h, max_h = max(1, height // 4), max(2, 3 * height // 4)
    min_w, max_w = max(1, width // 4), max(2, 3 * width // 4)
    region_h = int(torch.randint(min_h, max_h, (), generator=generator).item())
    region_w = int(torch.randint(min_w, max_w, (), generator=generator).item())
    top = int(torch.randint(0, height - region_h + 1, (), generator=generator).item())
    left = int(torch.randint(0, width - region_w + 1, (), generator=generator).item())
    rows = slice(top, top + region_h)
    cols = slice(left, left + region_w)

    category_out = category.clone()
    detail_out = detail.clone()
    if mode == "local_swap":
        category_out[:, :, rows, cols] = mismatched_category[:, :, rows, cols]
        detail_out[:, :, rows, cols] = mismatched_detail[:, :, rows, cols]
        labels[:, rows, cols] = CONFLICT
    else:
        category_out[:, :, rows, cols] = 0
        detail_out[:, :, rows, cols] = 0
        labels[:, rows, cols] = UNKNOWN
    return CorruptedSideInformation(category_out, detail_out, labels)


def negative_indices(current_ids, pool_ids):
    if pool_ids is None:
        return None
    result = []
    for row, current in enumerate(current_ids):
        found = next(
            (
                (row + offset) % len(pool_ids)
                for offset in range(len(pool_ids))
                if pool_ids[(row + offset) % len(pool_ids)] != current
            ),
            None,
        )
        if found is None:
            return None
        result.append(found)
    return result


def batched_stereo_teacher(batch, target_grid, side_grid, cache, teacher, device):
    forward, reverse = [], []
    for row, sample_id in enumerate(batch["input_ids"].reshape(-1).tolist()):
        if sample_id not in cache:
            cache[sample_id] = teacher(batch["img"][row], batch["cor_img"][row], target_grid, side_grid)
        f, r = cache[sample_id]
        forward.append(f)
        reverse.append(r)
    return torch.stack(forward).to(device), torch.stack(reverse).to(device)


def expand_batch_means(values, sizes):
    if not values:
        return
    values[:] = [value for value, size in zip(values, sizes) for _ in range(size)]


class CompleteEvaluationBatchSampler:
    def __init__(self, indices, batch_size, require_pairs=False):
        self.indices = list(indices)
        self.batch_size = max(2, batch_size) if require_pairs else batch_size
        self.require_pairs = require_pairs

    def __iter__(self):
        iterator = iter(self.indices)
        remaining = len(self.indices)
        while remaining:
            size = min(self.batch_size, remaining)
            if self.batch_size > 1 and remaining == self.batch_size + 1:
                size += 1
            yield [next(iterator) for _ in range(size)]
            remaining -= size

    def __len__(self):
        n = len(self.indices)
        count = math.ceil(n / self.batch_size)
        if self.batch_size > 1 and n > self.batch_size and n % self.batch_size == 1:
            count -= 1
        return count
