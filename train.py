"""
猫狗识别 — 统一训练脚本

使用方式:
    python train.py          # 依次训练两个模型
    python train.py --model cnn     # 仅自定义 CNN
    python train.py --model resnet  # 仅 ResNet-18
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from dataset import get_dataloaders
from models import CatDogCNN, create_resnet18, count_parameters

# ── 全局配置 ──────────────────────────────────────────────
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Trainer:
    """统一训练器，封装训练 / 验证 / 早停 / 日志"""

    def __init__(self, model: nn.Module, name: str, **kwargs):
        self.model = model.to(DEVICE)
        self.name = name
        self.epochs = kwargs.get("epochs", 30)
        self.lr = kwargs.get("lr", 1e-3)
        self.patience = kwargs.get("patience", 5)

        self.optimizer = AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=self.lr, weight_decay=1e-4,
        )
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=self.epochs)
        self.criterion = nn.CrossEntropyLoss()
        self.scaler = GradScaler("cuda") if DEVICE.type == "cuda" else None

        # 训练日志
        self.history = {"train_loss": [], "train_acc": [],
                        "val_loss":   [], "val_acc":   []}

    def run(self, train_loader, val_loader):
        best_val_acc = 0.0
        patience_counter = 0
        t_start = time.time()

        for epoch in range(1, self.epochs + 1):
            train_loss, train_acc = self._train_one_epoch(train_loader)
            val_loss, val_acc = self._validate(val_loader)

            # 记录
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)

            lr_now = self.scheduler.get_last_lr()[0]
            print(f"Epoch {epoch:2d}/{self.epochs} | "
                  f"LR: {lr_now:.2e} | "
                  f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2%} | "
                  f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2%}",
                  end="")

            # 保存最佳权重
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                torch.save(self.model.state_dict(),
                           OUTPUT_DIR / f"{self.name}_best.pth")
                print(" ✓ best")
            else:
                patience_counter += 1
                print()

            self.scheduler.step()

            # 早停
            if patience_counter >= self.patience:
                print(f"\n早停触发 — 验证精度连续 {self.patience} 轮未提升")
                break

        elapsed = time.time() - t_start
        print(f"\n[{self.name}] 训练完成 | "
              f"最佳验证精度: {best_val_acc:.2%} | "
              f"耗时: {elapsed:.0f}s ({elapsed/60:.1f}min)")

        # 保存训练曲线数据
        with open(OUTPUT_DIR / f"{self.name}_history.json", "w") as f:
            json.dump(self.history, f, indent=2)

        return best_val_acc, elapsed

    def _train_one_epoch(self, loader):
        self.model.train()
        total_loss, correct, total = 0.0, 0, 0

        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

            self.optimizer.zero_grad()
            if self.scaler:
                with autocast("cuda"):
                    outputs = self.model(imgs)
                    loss = self.criterion(outputs, labels)
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(imgs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += imgs.size(0)

        return total_loss / total, correct / total

    @torch.no_grad()
    def _validate(self, loader):
        self.model.eval()
        total_loss, correct, total = 0.0, 0, 0

        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            outputs = self.model(imgs)
            loss = self.criterion(outputs, labels)
            total_loss += loss.item() * imgs.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += imgs.size(0)

        return total_loss / total, correct / total


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    print(f"[设备] {DEVICE}")

    parser = argparse.ArgumentParser(description="猫狗识别 — 双模型训练")
    parser.add_argument("--model", choices=["cnn", "resnet", "both"],
                        default="both", help="训练哪个模型")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs_cnn", type=int, default=30)
    parser.add_argument("--epochs_resnet", type=int, default=15)
    parser.add_argument("--lr_cnn", type=float, default=1e-3)
    parser.add_argument("--lr_resnet", type=float, default=1e-4)
    args = parser.parse_args()

    # ── 数据 ──
    train_loader, val_loader, test_loader, n_train, n_val = get_dataloaders(
        batch_size=args.batch_size)
    print(f"[数据] 训练: {n_train}  |  验证: {n_val}  |  测试: {len(test_loader.dataset)}")

    results = {}

    # ════════════════ Model 1: 自定义 CNN ════════════════
    if args.model in ("cnn", "both"):
        print("\n" + "=" * 60)
        print("  Model 1: CatDogCNN (自定义 5 层 CNN)")
        print("=" * 60)
        cnn = CatDogCNN()
        total_p, train_p = count_parameters(cnn)
        print(f"参数量: {total_p:,} (可训练: {train_p:,})")

        trainer = Trainer(cnn, name="cnn",
                          epochs=args.epochs_cnn, lr=args.lr_cnn, patience=5)
        best_acc, elapsed = trainer.run(train_loader, val_loader)
        results["cnn"] = {"best_val_acc": best_acc, "time_s": elapsed}

    # ════════════════ Model 2: ResNet-18 ════════════════
    if args.model in ("resnet", "both"):
        print("\n" + "=" * 60)
        print("  Model 2: ResNet-18 (迁移学习)")
        print("=" * 60)
        resnet = create_resnet18(freeze_backbone=True)
        total_p, train_p = count_parameters(resnet)
        print(f"参数量: {total_p:,} (可训练: {train_p:,})")

        trainer = Trainer(resnet, name="resnet18",
                          epochs=args.epochs_resnet, lr=args.lr_resnet, patience=5)
        best_acc, elapsed = trainer.run(train_loader, val_loader)
        results["resnet18"] = {"best_val_acc": best_acc, "time_s": elapsed}

    # ── 汇总 ──
    print("\n" + "=" * 60)
    print("  训练结果汇总")
    print("=" * 60)
    for name, r in results.items():
        print(f"  {name:<12} | 最佳验证精度: {r['best_val_acc']:.2%}  |  "
              f"耗时: {r['time_s']:.0f}s ({r['time_s']/60:.1f}min)")

    with open(OUTPUT_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
