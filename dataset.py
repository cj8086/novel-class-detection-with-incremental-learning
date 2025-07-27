"""
CIFAR-100数据集处理
"""

import os
import pickle
from PIL import Image


from torch.utils.data import Dataset
import torchvision.transforms as transforms


class CIFAR100Dataset(Dataset):
    """CIFAR-100数据集"""

    def __init__(self, root, train=True, known_classes=None, transform=None):
        self.root = root
        self.train = train
        self.transform = transform

        # 设置已知类（前50类）
        if known_classes is None:
            self.known_classes = list(range(50))
        else:
            self.known_classes = known_classes

        # 加载数据
        if train:
            file_path = os.path.join(root, "train")
        else:
            file_path = os.path.join(root, "test")

        with open(file_path, "rb") as f:
            entry = pickle.load(f, encoding="latin1")
            self.data = entry["data"]
            self.labels = entry["fine_labels"]

        # 重塑数据
        self.data = self.data.reshape(-1, 3, 32, 32)
        self.data = self.data.transpose((0, 2, 3, 1))  # HWC格式

        # 过滤数据
        if train:
            # 训练集只包含已知类
            indices = [
                i for i, label in enumerate(self.labels) if label in self.known_classes
            ]
            self.data = self.data[indices]
            self.labels = [self.labels[i] for i in indices]
            # 重新映射标签
            self.labels = [self.known_classes.index(label) for label in self.labels]
        else:
            # 测试集包含所有类，未知类标记为-1
            new_labels = []
            for label in self.labels:
                if label in self.known_classes:
                    new_labels.append(self.known_classes.index(label))
                else:
                    new_labels.append(-1)
            self.labels = new_labels

        # 统计
        self.num_known = sum(1 for label in self.labels if label >= 0)
        self.num_unknown = sum(1 for label in self.labels if label == -1)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        img, label = self.data[index], self.labels[index]

        # 转换为PIL图像
        img = Image.fromarray(img)

        if self.transform is not None:
            img = self.transform(img)

        return img, label


def get_transforms(config):
    """获取数据变换"""

    if config.USE_DATA_AUGMENTATION:
        # 使用数据增强
        train_transform = transforms.Compose(
            [
                transforms.Resize(
                    config.INPUT_SIZE,
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.RandomCrop(config.INPUT_SIZE, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=config.PRETRAINED_MEAN, std=config.PRETRAINED_STD
                ),
            ]
        )
    else:
        # 不使用数据增强（论文发现短期训练时效果更好）
        train_transform = transforms.Compose(
            [
                transforms.Resize(
                    config.INPUT_SIZE,
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.CenterCrop(config.INPUT_SIZE),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=config.PRETRAINED_MEAN, std=config.PRETRAINED_STD
                ),
            ]
        )

    # 测试数据预处理
    test_transform = transforms.Compose(
        [
            transforms.Resize(
                config.INPUT_SIZE, interpolation=transforms.InterpolationMode.BICUBIC
            ),
            transforms.CenterCrop(config.INPUT_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=config.PRETRAINED_MEAN, std=config.PRETRAINED_STD
            ),
        ]
    )

    return train_transform, test_transform
