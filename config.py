"""
配置文件
"""

import os


class Config:
    """配置类"""

    # 路径设置
    ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_ROOT = os.path.join(ROOT_DIR, "datasets", "cifar-100-python")
    MODEL_PATH = os.path.join(ROOT_DIR, "models", "pytorch_model.bin")
    OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
    CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")

    # 模型设置 - 使用ViT-L/16
    MODEL_NAME = "vit_large_patch16_224"  # 更改为ViT-L/16
    INPUT_SIZE = 224  # 输入尺寸
    NUM_FEATURES = 1024  # ViT-L的特征维度
    PRETRAINED_MEAN = [0.5, 0.5, 0.5]
    PRETRAINED_STD = [0.5, 0.5, 0.5]

    # 数据集设置
    NUM_KNOWN_CLASSES = 50

    # 训练设置 - 基于论文优化
    BATCH_SIZE = 64  # ViT-L需要更小的batch size
    EPOCHS = 10  # 短期训练
    LEARNING_RATE = 0.03  # 使用论文中的高学习率
    MOMENTUM = 0.9
    WEIGHT_DECAY = 0.0  # 论文中没有使用weight decay
    NUM_WORKERS = 4
    WARMUP_STEPS = 5  # 只需要5步warmup
    GRAD_ACCUMULATION_STEPS = 16  # 增加梯度累积以达到有效batch size 1024
    GRAD_NORM_CLIP = 1.0  # 梯度裁剪

    # 模型微调设置
    FREEZE_LAYERS = 0  # 全模型微调，不冻结任何层
    USE_DATA_AUGMENTATION = False  # 短期训练不使用数据增强

    # 评估设置
    EVAL_INTERVAL = 1
    EARLY_STOPPING_PATIENCE = 2  # 早停耐心（轮数）

    # Mahalanobis设置
    MAHALANOBIS_LAYER = "features"  # 使用最后一层特征
    USE_RELATIVE_MAHALANOBIS = True  # 使用Relative Mahalanobis Distance
    NORMALIZE_FEATURES = True  # 特征归一化

    def __init__(self):
        """创建必要的目录"""
        os.makedirs(self.OUTPUT_DIR, exist_ok=True)
        os.makedirs(self.CHECKPOINT_DIR, exist_ok=True)
