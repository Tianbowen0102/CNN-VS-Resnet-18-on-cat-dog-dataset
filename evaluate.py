"""
猫狗识别 — 双模型评估与对比

生成:
  - 训练曲线对比图 (loss / accuracy)
  - 混淆矩阵对比图
  - 分类报告 (precision, recall, F1)
  - Kaggle 提交 CSV 文件
  - 推理时间对比
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import pandas as pd
import matplotlib
matplotlib.use("Agg")                                          # 非交互后端
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report)

from dataset import get_dataloaders, eval_transform
from models import CatDogCNN, create_resnet18

# ── 配置 ──────────────────────────────────────────────────
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 中文字体设置（Windows 用 SimHei，fallback 到英文）
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"


def load_model(model_type: str) -> tuple[torch.nn.Module, str]:
    """加载模型和对应权重"""
    weight_path = OUTPUT_DIR / f"{model_type}_best.pth"
    if model_type == "cnn":
        model = CatDogCNN()
    else:
        model = create_resnet18(freeze_backbone=True)
    model.load_state_dict(torch.load(weight_path, map_location=DEVICE, weights_only=True))
    model.to(DEVICE)
    model.eval()
    return model, model_type.upper()


@torch.no_grad()
def predict(loader, model):
    """全量推理，返回 (所有预测, 所有标签)"""
    preds, labels = [], []
    for imgs, lbls in loader:
        imgs = imgs.to(DEVICE)
        outputs = model(imgs)
        preds.extend(outputs.argmax(1).cpu().tolist())
        labels.extend(lbls.tolist())
    return np.array(preds), np.array(labels)


@torch.no_grad()
def predict_test(loader, model):
    """测试集推理，返回 (id 列表, 预测标签列表)"""
    ids, preds = [], []
    for imgs, img_ids in loader:
        imgs = imgs.to(DEVICE)
        outputs = model(imgs)
        preds.extend(outputs.argmax(1).cpu().tolist())
        ids.extend(img_ids.tolist() if isinstance(img_ids, list) else img_ids.tolist())
    return ids, preds


# ═══════════════════════════════════════════════════════════
# 可视化
# ═══════════════════════════════════════════════════════════

def plot_training_curves():
    """绘制两个模型的 loss / accuracy 曲线对比"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = {"cnn": "#1f77b4", "resnet18": "#d62728"}
    labels = {"cnn": "CatDogCNN (自定义)", "resnet18": "ResNet-18 (迁移学习)"}

    for name in ["cnn", "resnet18"]:
        path = OUTPUT_DIR / f"{name}_history.json"
        if not path.exists():
            continue
        hist = json.loads(path.read_text())
        epochs = range(1, len(hist["train_loss"]) + 1)
        c = colors[name]
        lbl = labels[name]

        axes[0].plot(epochs, hist["train_loss"], color=c, linestyle="-", label=f"{lbl} Train")
        axes[0].plot(epochs, hist["val_loss"],   color=c, linestyle="--", label=f"{lbl} Val")
        axes[1].plot(epochs, hist["train_acc"],  color=c, linestyle="-", label=f"{lbl} Train")
        axes[1].plot(epochs, hist["val_acc"],    color=c, linestyle="--", label=f"{lbl} Val")

    axes[0].set_title("Loss 曲线对比")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Accuracy 曲线对比")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "training_curves.png")
    print("[图表] training_curves.png 已保存")


def plot_confusion_matrices(test_preds_cnn, test_true, test_preds_resnet, test_true_r):
    """绘制两个模型的混淆矩阵"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    for ax, preds, true, title in [
        (axes[0], test_preds_cnn, test_true, "CatDogCNN (自定义 CNN)"),
        (axes[1], test_preds_resnet, test_true_r, "ResNet-18 (迁移学习)"),
    ]:
        cm = confusion_matrix(true, preds)
        im = ax.matshow(cm, cmap="Blues", alpha=0.8)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        fontsize=18, fontweight="bold")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Cat", "Dog"]); ax.set_yticklabels(["Cat", "Dog"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(title)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrices.png")
    print("[图表] confusion_matrices.png 已保存")


def measure_inference_speed(model, loader, warmup=5, runs=50):
    """测量单张图片平均推理时间 (ms)"""
    model.eval()
    # Warmup
    for i, (imgs, _) in enumerate(loader):
        if i >= warmup:
            break
        _ = model(imgs.to(DEVICE))

    torch.cuda.synchronize() if DEVICE.type == "cuda" else None
    times = []
    for imgs, _ in loader:
        imgs = imgs.to(DEVICE)
        t0 = time.perf_counter()
        _ = model(imgs)
        torch.cuda.synchronize() if DEVICE.type == "cuda" else None
        times.append((time.perf_counter() - t0) / imgs.size(0) * 1000)  # ms per image
        if len(times) >= runs:
            break
    return np.mean(times), np.std(times)


# ═══════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════

def main():
    # ── 加载数据 ──
    print("加载数据...")
    train_loader, val_loader, test_loader, n_train, n_val = get_dataloaders(batch_size=64)
    print(f"训练: {n_train}  |  验证: {n_val}  |  测试: {len(test_loader.dataset)}")

    models_to_eval = []
    for key in ["cnn", "resnet18"]:
        if (OUTPUT_DIR / f"{key}_best.pth").exists():
            models_to_eval.append(key)

    if not models_to_eval:
        print("未找到已训练的权重文件，请先运行 python train.py")
        return

    # ── 逐个模型评估 ──
    all_metrics = {}
    test_preds_dict = {}
    test_true_dict = {}

    for model_key in models_to_eval:
        model, display_name = load_model(model_key)
        print(f"\n{'='*60}\n  评估: {display_name}\n{'='*60}")

        # 分类报告
        preds, truths = predict(val_loader, model)
        acc = accuracy_score(truths, preds)
        prec = precision_score(truths, preds, average="macro")
        rec = recall_score(truths, preds, average="macro")
        f1 = f1_score(truths, preds, average="macro")

        all_metrics[model_key] = {
            "accuracy": round(acc, 4), "precision": round(prec, 4),
            "recall": round(rec, 4), "f1_score": round(f1, 4),
        }

        print(f"  Accuracy : {acc:.2%}")
        print(f"  Precision: {prec:.2%}")
        print(f"  Recall   : {rec:.2%}")
        print(f"  F1 Score : {f1:.2%}")
        print(f"\n{classification_report(truths, preds, target_names=['Cat', 'Dog'], zero_division=0)}")

        # 推理速度
        avg_t, std_t = measure_inference_speed(model, val_loader)
        all_metrics[model_key]["inference_ms"] = round(avg_t, 3)
        all_metrics[model_key]["inference_std_ms"] = round(std_t, 3)
        print(f"  推理速度: {avg_t:.2f} ± {std_t:.2f} ms/张")

        # 保存验证集预测用于混淆矩阵
        test_preds_dict[model_key] = preds
        test_true_dict[model_key] = truths

        # ── 生成 Kaggle 提交文件 ──
        ids, test_preds = predict_test(test_loader, model)
        sub = pd.DataFrame({"id": ids, "label": test_preds})
        sub_path = OUTPUT_DIR / f"submission_{model_key}.csv"
        sub.to_csv(sub_path, index=False)
        print(f"  提交文件: {sub_path} ({len(sub)} 条)")

    # ── 绘制图表 ──
    print("\n生成对比图表...")
    plot_training_curves()

    # 混淆矩阵 (两个模型都有时一起画)
    if len(models_to_eval) == 2:
        plot_confusion_matrices(
            test_preds_dict["cnn"], test_true_dict["cnn"],
            test_preds_dict["resnet18"], test_true_dict["resnet18"],
        )

    # ── 打印对比表 ──
    print("\n" + "=" * 70)
    print("  双模型性能对比")
    print("=" * 70)
    header = f"{'指标':<20} {'CatDogCNN':>15} {'ResNet-18':>15}"
    print(header)
    print("-" * 70)
    for metric in ["accuracy", "precision", "recall", "f1_score", "inference_ms"]:
        vals = [all_metrics[m].get(metric, "N/A") for m in models_to_eval]
        if metric == "inference_ms":
            row = f"{'推理时间 (ms/张)':<20} {vals[0]:>15.2f} {vals[1]:>15.2f}" if len(vals) == 2 else ""
        else:
            row = f"{metric:<20}" + "".join(
                f" {v:>14.2%}" if isinstance(v, float) else f" {str(v):>14}" for v in vals)
        print(row)

    # 保存指标
    with open(OUTPUT_DIR / "metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2, ensure_ascii=False)
    print(f"\n指标已保存至 {OUTPUT_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
