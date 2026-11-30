
from pathlib import Path
import csv
import numpy as np
from PIL import Image
from collections import Counter

project_root = Path(__file__).resolve().parent
csv_path = project_root / "datasets" / "split.csv"

with open(csv_path, "r", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

print("========== 数据集信息 ==========")
print("总样本数：", len(rows))

counts = Counter(row["split"] for row in rows)

for name, count in counts.items():
    print(name, count)

print("\n========== 图片尺寸检查 ==========")

for split in ["train", "val", "test"]:

    row = next(r for r in rows if r["split"] == split)

    image_path = project_root / row["image"]
    mask_path = project_root / row["mask"]

    with Image.open(image_path) as img:
        print(f"\n{split} RGB:")
        print("尺寸：", img.size)
        print("模式：", img.mode)

    with Image.open(mask_path) as mask:
        arr = np.asarray(mask.convert("RGB"))[:, :, 0]

        print(f"{split} Seg:")
        print("尺寸：", mask.size)
        print("类别ID：", np.unique(arr).tolist())

print("\n检查完成！")
