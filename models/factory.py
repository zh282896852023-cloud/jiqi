"""统一模型工厂与架构元数据。

三种架构均输出 13 类、接收 3 通道 RGB、logits 与输入同尺寸。
旧权重没有 architecture 字段时按 U-Net 兼容加载。
"""

from __future__ import annotations

from functools import lru_cache

import torch.nn as nn
from torchvision.models.segmentation import fcn_resnet50

from models.deeplabv3plus import DeepLabV3Plus
from models.unet import UNet

NUM_CLASSES = 13

ARCHITECTURES = {
    "unet": {
        "name": "U-Net",
        "short": "对称编码器—解码器",
        "description": "4 级下采样与跳跃连接，轻量稳定，兼容既有 best_unet.pth，适合课堂快速演示。",
        "summary": [
            "编码器：32→64→128→256→512 双层卷积 + 最大池化",
            "解码器：4 次转置卷积，与同级编码特征拼接",
            "输出：1×1 卷积映射到 13 类",
        ],
        "weights": "models/unet.py（复用原实现）",
    },
    "deeplabv3plus": {
        "name": "DeepLabV3+",
        "short": "ASPP + 低层特征解码器",
        "description": "ResNet-18 主干随机初始化，空洞空间金字塔池化聚合多尺度上下文，再用低层特征恢复边界。",
        "summary": [
            "主干：ResNet-18，取 stride 4 低层与 stride 32 高层特征",
            "ASPP：1×1、膨胀 6/12/18、全局池化共 5 个分支",
            "解码器：低层特征降维 48 通道，拼接后 3×3 融合并上采样",
        ],
        "weights": "models/deeplabv3plus.py（本项目实现，不使用预训练）",
    },
    "fcn": {
        "name": "FCN",
        "short": "torchvision FCN-ResNet50",
        "description": "torchvision 全卷积网络，ResNet-50 主干加 FCNHead 分类头，双线性插值上采样，输出逐像素分类。",
        "summary": [
            "主干：ResNet-50（weights=None，不下载预训练）",
            "分类头：FCNHead 卷积输出 1/8 分辨率 logits",
            "输出：双线性插值上采样 8 倍到输入分辨率，13 类",
        ],
        "weights": "torchvision.models.segmentation.fcn_resnet50",
    },
}

DEFAULT_ARCHITECTURE = "unet"


def normalize_architecture(value):
    key = str(value or DEFAULT_ARCHITECTURE).strip().lower()
    if key not in ARCHITECTURES:
        raise ValueError(f"不支持的架构：{value}；可选 {', '.join(ARCHITECTURES)}")
    return key


def resolve_checkpoint_architecture(checkpoint):
    """旧 checkpoint 无 architecture 字段时默认为 U-Net。"""
    return normalize_architecture(checkpoint.get("architecture") or DEFAULT_ARCHITECTURE)


class FCNResNet50(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.backbone = fcn_resnet50(
            weights=None,
            weights_backbone=None,
            num_classes=num_classes,
            aux_loss=False,
        )

    def forward(self, x):
        output = self.backbone(x)
        return output["out"] if isinstance(output, dict) else output


def build_model(architecture, num_classes=NUM_CLASSES):
    key = normalize_architecture(architecture)
    if key == "unet":
        return UNet(num_classes=num_classes)
    if key == "deeplabv3plus":
        return DeepLabV3Plus(num_classes=num_classes)
    return FCNResNet50(num_classes=num_classes)


@lru_cache(maxsize=1)
def architecture_params():
    """实例化一次统计真实参数量，随后释放。"""
    counts = {}
    for key in ARCHITECTURES:
        model = build_model(key)
        counts[key] = sum(parameter.numel() for parameter in model.parameters())
        del model
    return counts


def describe_architectures():
    params = architecture_params()
    return [
        {
            "id": key,
            "name": meta["name"],
            "short": meta["short"],
            "description": meta["description"],
            "summary": meta["summary"],
            "weights": meta["weights"],
            "params": params[key],
            "num_classes": NUM_CLASSES,
            "default": key == DEFAULT_ARCHITECTURE,
        }
        for key, meta in ARCHITECTURES.items()
    ]
