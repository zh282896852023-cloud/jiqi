
from pathlib import Path
from PIL import Image
import numpy as np

root = Path(__file__).resolve().parent / "data" / "lyft_udacity"

rgb_files = sorted(root.glob("**/CameraRGB/*.png"))

pixel_counts = np.zeros(256, dtype=np.uint64)

matched = 0
missing = 0
size_errors = 0
green_nonzero = 0
blue_nonzero = 0

print("开始检查全部标签，请稍等……")

for rgb_path in rgb_files:
    parts = list(rgb_path.relative_to(root).parts)
    index = parts.index("CameraRGB")
    parts[index] = "CameraSeg"

    seg_path = root.joinpath(*parts)

    if not seg_path.exists():
        missing += 1
        continue

    matched += 1

    with Image.open(rgb_path) as rgb_img, Image.open(seg_path) as seg_img:
        if rgb_img.size != seg_img.size:
            size_errors += 1

        arr = np.asarray(seg_img.convert("RGB"))

    pixel_counts += np.bincount(
        arr[:, :, 0].ravel(), minlength=256
    ).astype(np.uint64)

    green_nonzero += np.count_nonzero(arr[:, :, 1])
    blue_nonzero += np.count_nonzero(arr[:, :, 2])

ids = np.flatnonzero(pixel_counts)

print("\n========== 全量检查结果 ==========")
print("RGB图片数量：", len(rgb_files))
print("成功匹配数量：", matched)
print("缺失标签数量：", missing)
print("尺寸不一致数量：", size_errors)

print("\n红色通道类别ID：", ids.tolist())
print("绿色通道非零像素：", green_nonzero)
print("蓝色通道非零像素：", blue_nonzero)

print("\n========== 类别像素统计 ==========")

for i in ids:
    print(f"类别 {i}: {pixel_counts[i]}")

print("\n检查完成！")
