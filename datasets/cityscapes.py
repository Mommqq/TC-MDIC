import os
from random import random

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import torchvision.transforms.functional as TF


class PairCityscape(Dataset):
    def __init__(self, path, set_type, resize=(128, 256), random_flip=False):
        super().__init__()
        self.resize = resize
        self.random_flip = random_flip and set_type == "train"
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])

        left_root = os.path.join(path, "leftImg8bit", set_type)
        right_root = os.path.join(path, "rightImg8bit", set_type)
        cities = sorted(
            item for item in os.listdir(left_root)
            if os.path.isdir(os.path.join(left_root, item))
        )

        self.pairs = []
        for city in cities:
            left_dir = os.path.join(left_root, city)
            right_dir = os.path.join(right_root, city)
            stems = sorted(
                "_".join(filename.split("_")[:-1])
                for filename in os.listdir(left_dir)
                if os.path.splitext(filename)[-1].lower() == ".png"
            )
            for stem in stems:
                self.pairs.append((
                    os.path.join(left_dir, f"{stem}_leftImg8bit.png"),
                    os.path.join(right_dir, f"{stem}_rightImg8bit.png"),
                ))

    def _transform(self, left_img, right_img):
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
