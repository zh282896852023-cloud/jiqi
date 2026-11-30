"""训练集数据增强：几何操作同步作用于 RGB 与 mask，光度操作仅作用于 RGB。"""

import math
import random

from PIL import Image, ImageDraw, ImageEnhance


DEFAULT_AUGMENTATION = {
    "horizontal_flip": False,
    "random_crop": False,
    "color_jitter": False,
    "random_erasing": False,
    "rotation_degrees": 0.0,
    "flip_prob": 0.5,
    "crop_scale_min": 0.6,
    "color_strength": 0.2,
    "erase_prob": 0.25,
}
BOOL_KEYS = ("horizontal_flip", "random_crop", "color_jitter", "random_erasing")
FLOAT_RANGES = {
    "rotation_degrees": (0.0, 30.0),
    "flip_prob": (0.0, 1.0),
    "crop_scale_min": (0.1, 1.0),
    "color_strength": (0.0, 1.0),
    "erase_prob": (0.0, 1.0),
}


def validate_augmentation(value):
    """返回规范化副本；拒绝布尔冒充数字、未知字段、非有限值与越界参数。"""
    if value is None:
        return dict(DEFAULT_AUGMENTATION)
    if not isinstance(value, dict):
        raise ValueError("增强配置必须是 JSON 对象")
    unknown = set(value) - set(DEFAULT_AUGMENTATION)
    if unknown:
        raise ValueError(f"未知增强字段：{', '.join(sorted(unknown))}")
    config = dict(DEFAULT_AUGMENTATION)
    for key in BOOL_KEYS:
        item = value.get(key, config[key])
        if type(item) is not bool:
            raise ValueError(f"{key} 必须是布尔值")
        config[key] = item
    for key, (minimum, maximum) in FLOAT_RANGES.items():
        item = value.get(key, config[key])
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{key} 必须是数值")
        item = float(item)
        if not math.isfinite(item) or not minimum <= item <= maximum:
            raise ValueError(f"{key} 必须是 {minimum}–{maximum} 之间的有限数值")
        config[key] = item
    return config


def augmentation_enabled(config):
    return any(config[key] for key in BOOL_KEYS) or config["rotation_degrees"] > 0


def augmentation_summary(config):
    labels = []
    if config["horizontal_flip"]:
        labels.append(f"水平翻转(p={config['flip_prob']:g})")
    if config["random_crop"]:
        labels.append(f"随机裁剪(scale≥{config['crop_scale_min']:g})")
    if config["color_jitter"]:
        labels.append(f"颜色抖动(±{config['color_strength']:g})")
    if config["random_erasing"]:
        labels.append(f"随机擦除(p={config['erase_prob']:g}，仅RGB)")
    if config["rotation_degrees"] > 0:
        labels.append(f"旋转±{config['rotation_degrees']:g}°")
    return "、".join(labels) if labels else "全部关闭（保持原始训练行为）"


def apply_augmentation(image, mask, config, rng=None):
    """同步返回 PIL RGB 图像和 RGB mask；调用方负责最终尺寸与标签校验。"""
    rng = rng or random
    if config["horizontal_flip"] and rng.random() < config["flip_prob"]:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    if config["rotation_degrees"] > 0:
        angle = rng.uniform(-config["rotation_degrees"], config["rotation_degrees"])
        image = image.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=(0, 0, 0))
        mask = mask.rotate(angle, resample=Image.Resampling.NEAREST, expand=False, fillcolor=(0, 0, 0))

    if config["random_crop"]:
        width, height = image.size
        scale = rng.uniform(config["crop_scale_min"], 1.0)
        side = math.sqrt(scale)
        crop_width = max(1, min(width, round(width * side)))
        crop_height = max(1, min(height, round(height * side)))
        left = rng.randint(0, width - crop_width)
        top = rng.randint(0, height - crop_height)
        box = (left, top, left + crop_width, top + crop_height)
        image = image.crop(box)
        mask = mask.crop(box)

    if config["color_jitter"]:
        strength = config["color_strength"]
        for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
            factor = 1.0 + rng.uniform(-strength, strength)
            image = enhancer(image).enhance(factor)

    if config["random_erasing"] and rng.random() < config["erase_prob"]:
        width, height = image.size
        erase_area = width * height * rng.uniform(0.02, 0.15)
        aspect = rng.uniform(0.5, 2.0)
        erase_width = max(1, min(width, round(math.sqrt(erase_area * aspect))))
        erase_height = max(1, min(height, round(math.sqrt(erase_area / aspect))))
        left = rng.randint(0, width - erase_width)
        top = rng.randint(0, height - erase_height)
        # 仅遮挡 RGB；mask 不做擦除，背景补 0 只用于旋转的几何插值边界。
        ImageDraw.Draw(image).rectangle((left, top, left + erase_width, top + erase_height), fill=(0, 0, 0))

    return image, mask
