"""
猫狗识别 — 两个模型定义

Model 1: CatDogCNN — 自定义 5 层 CNN（从零训练）
Model 2: ResNet18 迁移学习（冻结 backbone + 替换分类头）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights


# ═══════════════════════════════════════════════════════════
# Model 1: 自定义 CNN
# ═══════════════════════════════════════════════════════════

class ConvBlock(nn.Module):
    """Conv2d → BatchNorm → ReLU → MaxPool"""

    def __init__(self, in_c: int, out_c: int, kernel: int = 3, pool: int = 2):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel, padding=kernel // 2, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.pool = nn.MaxPool2d(pool)

    def forward(self, x):
        return self.pool(F.relu(self.bn(self.conv(x))))


class CatDogCNN(nn.Module):
    """
    5 层卷积块 + 全局平均池化 + 2 层全连接

    Input: [B, 3, 224, 224]
    Conv1: 3→32   → [B, 32, 112, 112]
    Conv2: 32→64  → [B, 64,  56,  56]
    Conv3: 64→128 → [B, 128, 28,  28]
    Conv4: 128→256→ [B, 256, 14,  14]
    Conv5: 256→512→ [B, 512,  7,   7]
    GAP → 512 → FC(256) → FC(2)
    """
    def __init__(self, num_classes: int = 2, dropout: float = 0.5):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3,   32),
            ConvBlock(32,  64),
            ConvBlock(64,  128),
            ConvBlock(128, 256),
            ConvBlock(256, 512),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)       # → [B, 512, 1, 1]
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x)
        return self.classifier(x)


# ═══════════════════════════════════════════════════════════
# Model 2: ResNet-18 迁移学习
# ═══════════════════════════════════════════════════════════

def create_resnet18(num_classes: int = 2, freeze_backbone: bool = True):
    """
    加载 ImageNet 预训练 ResNet-18，替换最后的 FC 层。

    Parameters
    ----------
    num_classes : int  — 分类数（猫狗 = 2）
    freeze_backbone : bool — 是否冻结卷积层权重
    """
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # 替换分类头
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, num_classes),
    )

    return model


# ═══════════════════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════════════════

def count_parameters(model: nn.Module) -> tuple[int, int]:
    """返回 (总参数量, 可训练参数量)"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    cnn = CatDogCNN()
    resnet = create_resnet18()

    print("=" * 52)
    print(f"{'模型':<24} {'总参数':>10} {'可训练':>10}")
    print("-" * 52)
    for name, m in [("CatDogCNN (自定义)", cnn), ("ResNet-18 (迁移)", resnet)]:
        t, tr = count_parameters(m)
        print(f"{name:<24} {t:>10,} {tr:>10,}")
    print("=" * 52)

    # 前向传播测试
    dummy = torch.randn(4, 3, 224, 224)
    with torch.no_grad():
        print(f"\nCNN 输出:   {cnn(dummy).shape}")
        print(f"ResNet 输出:{resnet(dummy).shape}")
