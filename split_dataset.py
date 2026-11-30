
from pathlib import Path
import csv
from collections import Counter

# 项目路径
project_root = Path(__file__).resolve().parent
data_root = project_root / "data" / "lyft_udacity"

# 五个文件夹的划分方案
split_map = {
    "dataA": "train",
    "dataB": "train",
    "dataC": "train",
    "dataD": "val",
    "dataE": "test"
}

# 获取全部RGB图片
rgb_files = sorted(data_root.glob("**/CameraRGB/*.png"))

rows = []

for rgb_path in rgb_files:

    relative = rgb_path.relative_to(data_root)
    parts = list(relative.parts)

    group = parts[0]

    if group not in split_map:
        raise ValueError(f"未知数据文件夹：{group}")

    # 获取对应标签路径
    index = parts.index("CameraRGB")
    parts[index] = "CameraSeg"

    seg_path = data_root.joinpath(*parts)

    if not seg_path.exists():
        raise FileNotFoundError(f"标签缺失：{seg_path}")

    rows.append({
        "image": rgb_path.relative_to(project_root).as_posix(),
        "mask": seg_path.relative_to(project_root).as_posix(),
        "group": group,
        "split": split_map[group]
    })

# 检查总数量
if len(rows) != 5000:
    raise ValueError(f"图片数量异常：{len(rows)}")

# 统计划分结果
counts = Counter(row["split"] for row in rows)

# 保存CSV
output_path = project_root / "datasets" / "split.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["image", "mask", "group", "split"]
    )
    writer.writeheader()
    writer.writerows(rows)

print("========== 数据集划分完成 ==========")
print("总图片数量：", len(rows))
print("训练集：", counts["train"])
print("验证集：", counts["val"])
print("测试集：", counts["test"])
print("CSV保存位置：", output_path)
