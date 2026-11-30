
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np

# 项目目录
project_dir = Path(__file__).resolve().parent
data_dir = project_dir / "data" / "lyft_udacity"
results_dir = project_dir / "results"
results_dir.mkdir(exist_ok=True)

# 获取图片
rgb_files = sorted(data_dir.glob("**/CameraRGB/*.png"))

pairs = []

for rgb_path in rgb_files:
    relative = rgb_path.relative_to(data_dir)
    seg_parts = [
        "CameraSeg" if p == "CameraRGB" else p
        for p in relative.parts
    ]
    seg_path = data_dir.joinpath(*seg_parts)

    if seg_path.is_file():
        pairs.append((rgb_path, seg_path))

print("成功匹配数量：", len(pairs))
print("缺失标签数量：", len(rgb_files) - len(pairs))

if not pairs:
    raise RuntimeError("没有找到匹配的图片")

# 读取第一组图片
rgb_path, seg_path = pairs[0]

rgb = Image.open(rgb_path).convert("RGB")

with Image.open(seg_path) as im:
    original_mode = im.mode
    raw = np.array(im.convert("RGB"))

# 提取红色通道中的类别编号
class_ids = raw[:, :, 0]

unique_ids, counts = np.unique(
    class_ids, return_counts=True
)

print("\n========== 标签检查 ==========")
print("标签原始模式：", original_mode)
print("红色通道类别编号：", unique_ids.tolist())
print("绿色通道最大值：", raw[:, :, 1].max())
print("蓝色通道最大值：", raw[:, :, 2].max())

# CARLA 标签颜色映射
class_colors = {
    0: (0, 0, 0),          # 未标注
    1: (70, 70, 70),       # 建筑
    2: (190, 153, 153),    # 栅栏
    3: (250, 170, 160),    # 其他
    4: (220, 20, 60),      # 行人
    5: (153, 153, 153),    # 杆
    6: (157, 234, 50),    # 道路标线
    7: (128, 64, 128),    # 道路
    8: (244, 35, 232),    # 人行道
    9: (107, 142, 35),    # 植被
    10: (0, 0, 142),      # 车辆
    11: (102, 102, 156),  # 墙
    12: (220, 220, 0)     # 交通标志
}

class_names = {
    0: "Unlabeled",
    1: "Building",
    2: "Fence",
    3: "Other",
    4: "Pedestrian",
    5: "Pole",
    6: "RoadLine",
    7: "Road",
    8: "Sidewalk",
    9: "Vegetation",
    10: "Vehicle",
    11: "Wall",
    12: "TrafficSign"
}

# 生成颜色映射表
palette = np.zeros((256, 3), dtype=np.uint8)

for class_id, color in class_colors.items():
    palette[class_id] = color

# 未知类别使用醒目的紫色
for class_id in unique_ids:
    if int(class_id) not in class_colors:
        palette[int(class_id)] = (255, 0, 255)

# 将类别编号转换为彩色标签图
seg_color = palette[class_ids]

print("\n========== 类别统计 ==========")

for class_id, count in zip(unique_ids, counts):
    print(
        int(class_id),
        class_names.get(int(class_id), "Unknown"),
        "像素数量：",
        int(count)
    )

# 生成左右对照图
seg_image = Image.fromarray(seg_color)

width = rgb.width + seg_image.width
height = max(rgb.height, seg_image.height) + 40

canvas = Image.new("RGB", (width, height), "white")
draw = ImageDraw.Draw(canvas)

draw.text((10, 10), "RGB Original", fill="black")
draw.text((rgb.width + 10, 10), "Semantic Segmentation", fill="black")

canvas.paste(rgb, (0, 40))
canvas.paste(seg_image, (rgb.width, 40))

save_path = results_dir / "rgb_seg_preview.png"
canvas.save(save_path)

print("\n彩色标签图生成成功！")
print("保存位置：", save_path)
