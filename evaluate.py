#!/usr/bin/env python3
"""
评估脚本
"""

import os
import argparse
import torch
import torch.amp
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
import numpy as np

from config import Config
from dataset import CIFAR100Dataset, get_transforms
from model import VisionTransformerOOD
from ood_detectors import MahalanobisDetector
from utils import load_checkpoint, plot_roc_curve


def evaluate_model(checkpoint_path, config):
    """评估模型"""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 数据集
    print("\nLoading datasets...")
    _, test_transform = get_transforms(config)

    # 训练集（用于拟合Mahalanobis检测器）
    train_dataset = CIFAR100Dataset(
        root=config.DATA_ROOT,
        train=True,
        known_classes=list(range(config.NUM_KNOWN_CLASSES)),
        transform=test_transform,
    )

    # 测试集
    test_dataset = CIFAR100Dataset(
        root=config.DATA_ROOT,
        train=False,
        known_classes=list(range(config.NUM_KNOWN_CLASSES)),
        transform=test_transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
    )

    print(f"Test dataset: {len(test_dataset)} samples")
    print(f"Known: {test_dataset.num_known}, Unknown: {test_dataset.num_unknown}")

    # 模型
    print("\nCreating model...")
    print("Using Vision Transformer Large (ViT-L/16)")
    model = VisionTransformerOOD(
        num_classes=config.NUM_KNOWN_CLASSES,
        model_path=config.MODEL_PATH,
        freeze_layers=config.FREEZE_LAYERS,
    )

    # 加载检查点
    print(f"\nLoading checkpoint: {checkpoint_path}")
    checkpoint = load_checkpoint(checkpoint_path, model)
    model = model.to(device)
    model.eval()

    print("Checkpoint info:")
    print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"  AUROC: {checkpoint.get('auroc', 'N/A'):.2f}%")
    print(f"  Accuracy: {checkpoint.get('accuracy', 'N/A'):.2f}%")

    # 评估分类准确率
    print("\nEvaluating classification accuracy...")
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            # 只评估已知类
            known_mask = labels >= 0
            if not known_mask.any():
                continue

            images = images[known_mask].to(device)
            labels = labels[known_mask].to(device)

            with torch.amp.autocast_mode.autocast(device_type="cuda", enabled=True):
                outputs = model(images, return_features=False)

            _, predicted = outputs.max(1)

            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    accuracy = 100.0 * correct / total
    print(f"Classification accuracy (known classes): {accuracy:.2f}%")

    # OOD检测评估
    detector_type = (
        "Relative Mahalanobis"
        if config.USE_RELATIVE_MAHALANOBIS
        else "Standard Mahalanobis"
    )
    print(f"\nEvaluating {detector_type} OOD detection...")

    # 创建检测器
    detector = MahalanobisDetector(
        config.NUM_KNOWN_CLASSES,
        model.feat_dim,
        use_relative=config.USE_RELATIVE_MAHALANOBIS,
        normalize_features=config.NORMALIZE_FEATURES,
    )

    # 拟合检测器
    print("Fitting Mahalanobis detector...")
    detector.fit(model, train_loader, device)

    # 获取OOD分数
    print("Computing Mahalanobis scores...")
    scores, labels = detector.get_ood_scores(model, test_loader, device)

    # 计算指标
    auroc = roc_auc_score(labels, scores) * 100
    auprc = average_precision_score(labels, scores) * 100

    # 计算FPR@95
    fpr, tpr, thresholds = roc_curve(labels, scores)
    idx = np.argmin(np.abs(tpr - 0.95))
    fpr95 = fpr[idx] * 100

    print("\n" + "=" * 60)
    print(f"{detector_type} OOD Detection Results")
    print("=" * 60)
    print(f"AUROC: {auroc:.2f}%")
    print(f"AUPRC: {auprc:.2f}%")
    print(f"FPR@95: {fpr95:.2f}%")
    print("=" * 60)

    # 检查是否达标
    if auroc >= 94.0:
        print(f"\n[SUCCESS] Target achieved! AUROC: {auroc:.2f}% >= 94%")
    else:
        print(f"\n[FAILED] Target not met. AUROC: {auroc:.2f}% < 94%")

    # 保存ROC曲线
    roc_path = os.path.join(config.OUTPUT_DIR, "roc_curve.png")
    plot_roc_curve(scores, labels, roc_path)
    print(f"\nROC curve saved to: {roc_path}")

    return auroc, accuracy


def main():
    parser = argparse.ArgumentParser(description="Evaluate Mahalanobis OOD Detection")
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="path to checkpoint file"
    )
    args = parser.parse_args()

    # 配置
    config = Config()

    print("=" * 80)
    print("Mahalanobis OOD Detection Evaluation")
    print("Model: Vision Transformer Large (ViT-L/16)")
    print("=" * 80)

    # 评估
    auroc, accuracy = evaluate_model(args.checkpoint, config)


if __name__ == "__main__":
    main()
