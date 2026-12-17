import os
import re
import glob
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T


class SeismicNoiseDataset(Dataset):
    def __init__(self, img_dir, transform=None):
        self.img_paths = sorted(glob.glob(os.path.join(img_dir, "*.png")))
        if len(self.img_paths) == 0:
            raise FileNotFoundError(f"Nenhuma imagem encontrada em: {img_dir}")
        self.transform = transform

    def _extract_class(self, path):
        match = re.search(r"_c(\d+)_", os.path.basename(path))
        return int(match.group(1)) if match else 0

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        path = self.img_paths[idx]
        img = Image.open(path).convert("RGB")
        label = self._extract_class(path)

        if self.transform is not None:
            # JEPA recebe duas views (v1, v2) por amostra
            v1 = self.transform(img)
            v2 = self.transform(img)
            return (v1, v2), label

        return img, label


def build_seismic_loaders(data_root, img_size=128, batch_size=32, num_workers=0):
    train_transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        T.RandomHorizontalFlip(p=0.5),
        T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    val_transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    train_ds = SeismicNoiseDataset(
        os.path.join(data_root, "train", "images"), transform=train_transform
    )
    val_ds = SeismicNoiseDataset(
        os.path.join(data_root, "val", "images"), transform=val_transform
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader