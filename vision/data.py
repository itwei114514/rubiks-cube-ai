"""Dataset and DataLoader helpers for the synthetic single-face dataset."""
from __future__ import annotations

import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


LABEL_TO_INDEX = {letter: index for index, letter in enumerate("URFDLB")}


class FaceGridDataset(Dataset):
    def __init__(self, root: str | Path, split: str, image_size: int = 128, train: bool = False):
        self.root = Path(root)
        self.split = split
        self.image_size = image_size
        self.rows: list[dict] = []
        manifest = self.root / f"{split}.csv"
        with open(manifest, "r", newline="", encoding="utf-8") as handle:
            self.rows = list(csv.DictReader(handle))
        if not self.rows:
            raise RuntimeError(f"empty dataset manifest: {manifest}")
        self.transform = self._build_transform(train)

    def _build_transform(self, train: bool) -> transforms.Compose:
        if train:
            return transforms.Compose(
                [
                    transforms.RandomAffine(
                        degrees=3.0,
                        translate=(0.035, 0.035),
                        scale=(0.86, 1.05),
                        interpolation=transforms.InterpolationMode.BICUBIC,
                        fill=0,
                    ),
                    transforms.RandomPerspective(distortion_scale=0.035, p=0.25, fill=0),
                    transforms.ColorJitter(
                        brightness=0.16,
                        contrast=0.16,
                        saturation=0.12,
                        hue=0.018,
                    ),
                    transforms.RandomApply(
                        [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.9))],
                        p=0.18,
                    ),
                    transforms.Resize((self.image_size, self.image_size)),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                ]
            )
        return transforms.Compose(
            [
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image = Image.open(self.root / row["image"]).convert("RGB")
        image = self.transform(image)
        labels = torch.tensor(
            [LABEL_TO_INDEX[row[f"c{i}"]] for i in range(9)],
            dtype=torch.long,
        )
        state_id = int(row["state_id"])
        return image, labels, state_id


def build_loader(
    root: str | Path,
    split: str,
    image_size: int,
    batch_size: int,
    workers: int,
    train: bool,
) -> DataLoader:
    dataset = FaceGridDataset(root, split, image_size=image_size, train=train)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        prefetch_factor=2 if workers > 0 else None,
        drop_last=train,
    )

