import os
from random import random

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import torchvision.transforms.functional as TF


class PairKitti(Dataset):
    def __init__(self, path, set_type, stereo=True, resize=(128, 256), random_flip=False):
        super().__init__()
        self.resize = resize
        self.random_flip = random_flip and set_type == "train"
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])

        prefix = "KITTI_stereo_" if stereo else "KITTI_general_"
        idx_path = os.path.join(path, "data_paths", f"{prefix}{set_type}.txt")
        with open(idx_path, "r", encoding="utf-8") as handle:
            lines = [line.strip() for line in handle if line.strip()]

        self.pairs = [
            (os.path.join(path, lines[i]), os.path.join(path, lines[i + 1]))
            for i in range(0, len(lines), 2)
        ]

    def _transform(self, left_img, right_img):
        left_img = TF.center_crop(left_img, (370, 740))
        right_img = TF.center_crop(right_img, (370, 740))
        left_img = TF.resize(left_img, self.resize)
        right_img = TF.resize(right_img, self.resize)
        if self.random_flip and random() > 0.5:
            left_img = TF.hflip(left_img)
            right_img = TF.hflip(right_img)
        return self.to_tensor(left_img), self.to_tensor(right_img)

    def __getitem__(self, index):
        left_path, right_path = self.pairs[index]
        left_img = Image.open(left_path).convert("RGB")
        right_img = Image.open(right_path).convert("RGB")
        img, cor_img = self._transform(left_img, right_img)
        return {
            "img": img,
            "cor_img": cor_img,
            "path_pair": (left_path, right_path),
            "input_ids": index,
        }

    def __len__(self):
        return len(self.pairs)
