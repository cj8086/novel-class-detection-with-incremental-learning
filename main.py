#!/usr/bin/env python3
"""
主训练脚本 - Mahalanobis OOD检测
"""

import os
import torch

from torch.utils.data import DataLoader
from torch.cuda.amp.grad_scaler import GradScaler

from config import Config
from dataset import CIFAR100Dataset, get_transforms
from model import VisionTransformerOOD
from trainer import Trainer, create_optimizer, create_scheduler
from utils import set_seed, save_checkpoint


def main():
    # 设置随机种子
    set_seed(42)

    # 配置
    config = Config()

    print("=" * 80)
    print("Mahalanobis OOD Detection with Vision Transformer Large (ViT-L/16)")
    print("Target: AUROC >= 94%")
    print("Strategy: High LR (0.03), Short warmup (5 steps), No augmentation")
    print("Model: ViT-L/16 (304M params) - Same as paper!")
    print("=" * 80)

    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 启用混合精度训练
    scaler = GradScaler()

    # 数据集
    print("\nLoading datasets...")
    train_transform, test_transform = get_transforms(config)

    print(f"Data augmentation: {config.USE_DATA_AUGMENTATION}")

    train_dataset = CIFAR100Dataset(
        root=config.DATA_ROOT,
        train=True,
        known_classes=list(range(config.NUM_KNOWN_CLASSES)),
        transform=train_transform,
    )

    test_dataset = CIFAR100Dataset(
        root=config.DATA_ROOT,
        train=False,
        known_classes=list(range(config.NUM_KNOWN_CLASSES)),
        transform=test_transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
        drop_last=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
    )

    print(f"Train dataset: {len(train_dataset)} samples")
    print(f"Test dataset: {len(test_dataset)} samples")
    print(
        f"Known classes: {test_dataset.num_known}, Unknown classes: {test_dataset.num_unknown}"
    )

    # 模型
    print("\nCreating model...")
    model = VisionTransformerOOD(
        num_classes=config.NUM_KNOWN_CLASSES,
        model_path=config.MODEL_PATH,
        freeze_layers=config.FREEZE_LAYERS,
    )
    gpu_count = torch.cuda.device_count()
    print(f"GPUs: {gpu_count}")
    # if gpu_count > 1:
    #     print(f"Enabling DataParallel on {gpu_count} GPUs")
    #     model = torch.nn.DataParallel(model)
    model = model.to(device)

    # 创建优化器
    print("\nCreating optimizer...")
    optimizer = create_optimizer(model, config)
    print(f"Base learning rate: {config.LEARNING_RATE}")
    print(f"Gradient accumulation steps: {config.GRAD_ACCUMULATION_STEPS}")

    # 计算总训练步数（考虑梯度累积）
    steps_per_epoch = len(train_loader) // config.GRAD_ACCUMULATION_STEPS
    total_steps = steps_per_epoch * config.EPOCHS

    # 创建学习率调度器
    print(f"\nCreating scheduler (warmup: {config.WARMUP_STEPS} steps)...")
    scheduler = create_scheduler(optimizer, config, total_steps)

    # 训练器
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        config=config,
    )

    # 训练循环
    print("\nStarting training...")
    print(f"Total steps: {total_steps}, Steps per epoch: {steps_per_epoch}")
    print(f"Early stopping patience: {config.EARLY_STOPPING_PATIENCE} epochs")
    best_auroc = 0
    patience_counter = 0
    target_achieved = False

    for epoch in range(config.EPOCHS):
        print(f"\nEpoch [{epoch + 1}/{config.EPOCHS}]")
        print(f"Learning rate: {trainer.get_learning_rate():.6f}")

        # 训练
        train_loss, train_acc = trainer.train_epoch(train_loader, epoch)
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")

        # 评估
        if (epoch + 1) % config.EVAL_INTERVAL == 0:
            auroc, accuracy = trainer.evaluate(test_loader, train_loader)
            detector_type = (
                "Relative Mahalanobis"
                if config.USE_RELATIVE_MAHALANOBIS
                else "Mahalanobis"
            )
            print(f"Test Acc: {accuracy:.2f}%, {detector_type} AUROC: {auroc:.2f}%")

            # 保存最佳模型
            if auroc > best_auroc:
                best_auroc = auroc
                patience_counter = 0  # 重置耐心计数器
                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    auroc=auroc,
                    accuracy=accuracy,
                    filepath=os.path.join(config.CHECKPOINT_DIR, "best_model.pth"),
                )
                print(f"Saved best model with AUROC: {best_auroc:.2f}%")

                if best_auroc >= 94.0 and not target_achieved:
                    print(
                        f"\n[SUCCESS] Achieved target AUROC: {best_auroc:.2f}% >= 94%"
                    )
                    target_achieved = True
            else:
                # 没有改进，增加耐心计数器
                patience_counter += 1
                print(
                    f"No improvement. Patience: {patience_counter}/{config.EARLY_STOPPING_PATIENCE}"
                )

                if patience_counter >= config.EARLY_STOPPING_PATIENCE:
                    print(
                        f"\nEarly stopping triggered after {config.EARLY_STOPPING_PATIENCE} epochs without improvement"
                    )
                    break

    print(f"\nTraining completed! Best AUROC: {best_auroc:.2f}%")

    if best_auroc >= 94.0:
        print("\nCongratulations! Successfully achieved the target of 94% AUROC!")
    else:
        print("\nTarget not achieved. Consider:")
        print("- Training for more epochs")
        print("- Fine-tuning the learning rate")


if __name__ == "__main__":
    main()
