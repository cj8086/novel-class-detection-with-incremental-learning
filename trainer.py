"""
训练器实现
"""

import torch
import torch.amp
import torch.nn as nn
from tqdm import tqdm
import numpy as np
from torch.nn.utils.clip_grad import clip_grad_norm_
from sklearn.metrics import roc_auc_score

from ood_detectors import MahalanobisDetector


class Trainer:
    """训练器类"""

    def __init__(self, model, optimizer, scheduler, device, config):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config
        self.criterion = nn.CrossEntropyLoss()

        # 创建Mahalanobis检测器
        self.mahalanobis_detector = MahalanobisDetector(
            config.NUM_KNOWN_CLASSES,
            model.feat_dim,
            use_relative=config.USE_RELATIVE_MAHALANOBIS,
            normalize_features=config.NORMALIZE_FEATURES,
        )

        # 梯度累积相关
        self.grad_accumulation_steps = config.GRAD_ACCUMULATION_STEPS
        self.effective_batch_size = config.BATCH_SIZE * config.GRAD_ACCUMULATION_STEPS
        print(
            f"Effective batch size: {self.effective_batch_size} (batch_size={config.BATCH_SIZE} x grad_accum={config.GRAD_ACCUMULATION_STEPS})"
        )

    def train_epoch(self, train_loader, epoch):
        """训练一个epoch"""
        self.model.train()

        total_loss = 0
        correct = 0
        total = 0
        accumulation_loss = 0

        # 重置优化器梯度
        self.optimizer.zero_grad()

        pbar = tqdm(train_loader, desc=f"Training Epoch {epoch + 1}")
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(self.device), targets.to(self.device)

            # 混合精度训练
            with torch.amp.autocast_mode.autocast(device_type="cuda", enabled=True):
                # 前向传播
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)

                # 梯度累积：将损失除以累积步数
                loss = loss / self.grad_accumulation_steps

            # 反向传播
            loss.backward()
            accumulation_loss += loss.item()

            # 每累积一定步数后更新参数
            if (batch_idx + 1) % self.grad_accumulation_steps == 0:
                # 梯度裁剪
                clip_grad_norm_(
                    self.model.parameters(), max_norm=self.config.GRAD_NORM_CLIP
                )

                # 更新参数
                self.optimizer.step()
                self.optimizer.zero_grad()

                # 更新学习率
                if self.scheduler is not None:
                    self.scheduler.step()

                # 记录累积的损失
                total_loss += accumulation_loss
                accumulation_loss = 0

            # 统计
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            # 更新进度条
            if batch_idx % 10 == 0:
                current_lr = self.get_learning_rate()
                pbar.set_postfix(
                    {
                        "Loss": f"{loss.item() * self.grad_accumulation_steps:.4f}",
                        "Acc": f"{100.0 * correct / total:.2f}%",
                        "LR": f"{current_lr:.6f}",
                    }
                )

        # 处理最后不足累积步数的批次
        if (batch_idx + 1) % self.grad_accumulation_steps != 0:
            clip_grad_norm_(
                self.model.parameters(), max_norm=self.config.GRAD_NORM_CLIP
            )
            self.optimizer.step()
            self.optimizer.zero_grad()
            if self.scheduler is not None:
                self.scheduler.step()
            total_loss += accumulation_loss

        avg_loss = total_loss / (len(train_loader) // self.grad_accumulation_steps)
        accuracy = 100.0 * correct / total

        return avg_loss, accuracy

    def evaluate(self, test_loader, train_loader):
        """评估模型性能和OOD检测"""
        self.model.eval()

        # 首先评估分类准确率
        correct = 0
        total = 0

        with torch.no_grad():
            for inputs, targets in test_loader:
                # 只评估已知类
                known_mask = targets >= 0
                if not known_mask.any():
                    continue

                inputs = inputs[known_mask].to(self.device)
                targets = targets[known_mask].to(self.device)

                with torch.amp.autocast_mode.autocast(device_type="cuda", enabled=True):
                    outputs = self.model(inputs)

                _, predicted = outputs.max(1)

                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

        accuracy = 100.0 * correct / total if total > 0 else 0

        # 更新Mahalanobis检测器
        print("Fitting Mahalanobis detector...")
        self.mahalanobis_detector.fit(self.model, train_loader, self.device)

        # 计算OOD检测性能
        print("Computing OOD scores...")
        scores, labels = self.mahalanobis_detector.get_ood_scores(
            self.model, test_loader, self.device
        )

        # 计算AUROC
        auroc = roc_auc_score(labels, scores) * 100

        return auroc, accuracy

    def get_learning_rate(self):
        """获取当前学习率"""
        for param_group in self.optimizer.param_groups:
            return param_group["lr"]


def create_optimizer(model, config):
    """创建优化器 - 使用SGD"""
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.LEARNING_RATE,
        momentum=config.MOMENTUM,
        weight_decay=config.WEIGHT_DECAY,
    )

    return optimizer


def create_scheduler(optimizer, config, total_steps):
    """创建学习率调度器 - 模仿论文设置"""
    from torch.optim.lr_scheduler import LambdaLR

    def lr_schedule(step):
        """Linear warmup followed by cosine decay"""
        if step < config.WARMUP_STEPS:
            # Linear warmup
            return float(step) / float(max(1, config.WARMUP_STEPS))
        else:
            # Cosine decay
            progress = float(step - config.WARMUP_STEPS) / float(
                max(1, total_steps - config.WARMUP_STEPS)
            )
            return 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = LambdaLR(optimizer, lr_lambda=lr_schedule)

    return scheduler
