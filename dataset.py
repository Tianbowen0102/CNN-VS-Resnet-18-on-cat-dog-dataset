"""
猫狗识别 — 数据加载与预处理
从 kaggle/train/ 目录加载图片，文件名即标签 (cat.X.jpg / dog.X.jpg)
"""
import io
import sys
if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import os
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image

# ── 路径常量 ──────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent / "kaggle"
TRAIN_DIR = BASE_DIR / "train"
TEST_DIR = BASE_DIR / "test1"


class CatDogDataset(Dataset):
    """从文件夹加载猫狗图片，根据文件名解析标签（cat=0, dog=1）"""

    def __init__(self, file_paths: list[Path], transform=None):
        self.file_paths = file_paths
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        image = Image.open(path).convert("RGB")
        label = 0 if path.stem.startswith("cat") else 1

        if self.transform:
            image = self.transform(image)

        return image, label


class TestDataset(Dataset):
    """测试集：图片编号即 id，无标签"""

    def __init__(self, file_paths: list[Path], transform=None):
        self.file_paths = file_paths
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        image = Image.open(path).convert("RGB")
        img_id = int(path.stem)  # 文件名去掉扩展名就是 id

        if self.transform:
            image = self.transform(image)

        return image, img_id


# ── 数据增强与归一化 ──────────────────────────────────────

# 训练集增强（含随机裁剪、翻转、颜色抖动）
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],   # ImageNet stats
                         std=[0.229, 0.224, 0.225]),
])

# 验证 / 测试集预处理（仅缩放 + 中心裁剪）
eval_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def get_dataloaders(batch_size: int = 64, val_split: float = 0.2,
                    num_workers: int = 4, seed: int = 42):
    """
    返回 train_loader, val_loader, test_loader

    Parameters
    ----------
    batch_size : int
    val_split : float  — 验证集比例
    num_workers : int — DataLoader 子进程数
    seed : int        — 随机种子，保证可复现
    """
    random.seed(seed)
    torch.manual_seed(seed)

    # ── 收集所有训练图片路径 ──
    all_files = sorted(TRAIN_DIR.glob("*.jpg"))
    if not all_files:
        raise FileNotFoundError(f"未找到训练图片，请确认 {TRAIN_DIR} 路径正确")

    # ── 划分训练集 / 验证集 ──
    val_size = int(len(all_files) * val_split)
    train_size = len(all_files) - val_size
    train_files, val_files = random_split(all_files, [train_size, val_size])

    train_ds = CatDogDataset(list(train_files), transform=train_transform)
    val_ds = CatDogDataset(list(val_files), transform=eval_transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)

    # ── 测试集 ──
    test_files = sorted(TEST_DIR.glob("*.jpg"), key=lambda p: int(p.stem))
    test_ds = TestDataset(test_files, transform=eval_transform)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader, len(train_ds), len(val_ds)


if __name__ == "__main__":
    # 快速自检
    tl, vl, test_l, n_train, n_val = get_dataloaders(batch_size=8)
    imgs, labels = next(iter(tl))
    print(f"训练集: {n_train} 张  |  验证集: {n_val} 张  |  测试集: {len(test_l.dataset)} 张")
    print(f"Batch 形状: {imgs.shape}  |  标签: {labels.tolist()}")
