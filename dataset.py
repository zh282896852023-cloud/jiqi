
from pathlib import Path
import csv
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from augmentation import augmentation_enabled, apply_augmentation, validate_augmentation

# 项目路径
ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "datasets" / "split.csv"

# 图片尺寸：宽512，高384
IMAGE_SIZE = (512, 384)
NUM_CLASSES = 13


class LyftSegDataset(Dataset):

    def __init__(self, split, csv_path=None, augmentation=None):
        self.rows = []
        self.split = split
        self.augmentation = validate_augmentation(augmentation)
        # 未显式传配置时完全关闭，保持原 train.py 与直接运行 dataset.py 的旧行为。
        self.augmentation_active = split == "train" and augmentation is not None and augmentation_enabled(self.augmentation)
        source = Path(csv_path) if csv_path else CSV_PATH
        if not source.is_file():
            raise FileNotFoundError(f"划分文件不存在：{source}")

        with open(source, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)

            self.rows = [
                row for row in reader
                if row["split"] == split
            ]

        if not self.rows:
            raise RuntimeError(f"{split} 数据集为空！")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):

        row = self.rows[idx]

        image_path = ROOT / row["image"]
        mask_path = ROOT / row["mask"]

        # 读取 RGB 图片与离散 Seg 标签，几何增强使用同一组随机参数。
        with Image.open(image_path) as source:
            img = source.convert("RGB")
        with Image.open(mask_path) as source:
            mask = source.convert("RGB")
        if self.augmentation_active:
            img, mask = apply_augmentation(img, mask, self.augmentation, rng=random)

        img = img.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
        mask = mask.resize(IMAGE_SIZE, Image.Resampling.NEAREST)
        image = np.asarray(img, dtype=np.float32) / 255.0
        mask = np.asarray(mask)[:, :, 0].copy()

        # 检查标签范围
        if mask.min() < 0 or mask.max() >= NUM_CLASSES:
            raise ValueError(
                f"标签类别超出范围：{np.unique(mask)}"
            )

        # 转换为 Tensor
        image = torch.from_numpy(image).permute(2, 0, 1)
        mask = torch.from_numpy(
            mask.astype(np.int64)
        )

        return image, mask


if __name__ == "__main__":

    train_dataset = LyftSegDataset("train")
    val_dataset = LyftSegDataset("val")
    test_dataset = LyftSegDataset("test")

    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    print("训练集数量：", len(train_dataset))
    print("验证集数量：", len(val_dataset))
    print("测试集数量：", len(test_dataset))

    images, masks = next(iter(train_loader))

    print("\n===== 数据读取测试 =====")
    print("图片 Tensor 形状：", images.shape)
    print("标签 Tensor 形状：", masks.shape)
    print("标签类别 ID：", torch.unique(masks).tolist())

    print("\nGPU 是否可用：", torch.cuda.is_available())
    print("数据读取测试成功！")
