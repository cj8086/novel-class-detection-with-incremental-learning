"""
Vision Transformer模型定义
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class VisionTransformerOOD(nn.Module):
    """用于OOD检测的Vision Transformer"""

    def __init__(self, num_classes=50, model_path=None, freeze_layers=0):
        super().__init__()

        # 创建ViT-L模型
        print("Loading Vision Transformer Large (ViT-L/16)...")
        self.backbone = timm.create_model(
            "vit_large_patch16_224",
            pretrained=False,
            num_classes=0,  # 移除原始分类头
            img_size=224,  # 使用224输入尺寸
        )

        # 加载预训练权重
        if model_path and os.path.exists(model_path):
            print(f"Loading weights from {model_path}")
            state_dict = torch.load(model_path, map_location="cpu", weights_only=False)

            # 处理可能的格式问题
            if isinstance(state_dict, dict):
                if "model" in state_dict:
                    state_dict = state_dict["model"]
                elif "state_dict" in state_dict:
                    state_dict = state_dict["state_dict"]

            # 移除分类头权重
            state_dict = {
                k: v
                for k, v in state_dict.items()
                if not k.startswith("head.") and not k.startswith("fc.")
            }

            # 检查是否需要处理位置编码
            if (
                "pos_embed" in state_dict
                and state_dict["pos_embed"].shape != self.backbone.pos_embed.shape
            ):
                print(
                    f"Position embedding shape mismatch, keeping model's initialization"
                )
                state_dict.pop("pos_embed")

            # 加载权重
            missing, unexpected = self.backbone.load_state_dict(
                state_dict, strict=False
            )
            print(
                f"Loaded pretrained weights (missing: {len(missing)}, unexpected: {len(unexpected)})"
            )

            # 打印一些缺失的键以便调试
            if missing:
                print(f"Missing keys sample: {missing[:5]}")
        else:
            print(f"ERROR: Pretrained weights not found at {model_path}")
            print("Training ViT from scratch is very difficult and slow!")
            raise FileNotFoundError(
                f"Pretrained weights required but not found at {model_path}"
            )

        # 冻结层（如果需要）
        if freeze_layers > 0:
            self._freeze_layers(freeze_layers)

        # 获取特征维度 - ViT-L是1024
        self.feat_dim = self.backbone.num_features  # 1024 for ViT-L
        print(f"Feature dimension: {self.feat_dim}")

        # 新的分类头
        self.classifier = nn.Linear(self.feat_dim, num_classes)

        # 初始化分类头 - 使用较大的std
        nn.init.trunc_normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

        # 统计参数
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(
            f"Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.1f}%)"
        )

        # 打印模型信息
        num_blocks = (
            len(self.backbone.blocks) if hasattr(self.backbone, "blocks") else 24
        )
        print(f"Number of transformer blocks: {num_blocks}")

    def _freeze_layers(self, freeze_layers):
        """冻结前N层"""
        # 冻结patch embedding
        for param in self.backbone.patch_embed.parameters():
            param.requires_grad = False

        # 冻结位置编码
        if hasattr(self.backbone, "pos_embed"):
            self.backbone.pos_embed.requires_grad = False

        # 冻结cls token
        if hasattr(self.backbone, "cls_token"):
            self.backbone.cls_token.requires_grad = False

        # 冻结前N个transformer blocks
        if hasattr(self.backbone, "blocks"):
            for i, block in enumerate(self.backbone.blocks):
                if i < freeze_layers:
                    for param in block.parameters():
                        param.requires_grad = False
                else:
                    for param in block.parameters():
                        param.requires_grad = True

        # 确保norm和head是可训练的
        if hasattr(self.backbone, "norm"):
            for param in self.backbone.norm.parameters():
                param.requires_grad = True

        print(f"Froze {freeze_layers} layers.")

    def forward(self, x, return_features=False):
        """前向传播"""
        # 提取特征
        features = self.backbone(x)

        # 特征归一化（可选）
        if return_features:
            features_norm = F.normalize(features, p=2, dim=1)

        # 分类
        logits = self.classifier(features)

        if return_features:
            return logits, features_norm
        else:
            return logits
