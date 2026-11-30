
from pathlib import Path
from collections import Counter

root = Path(__file__).resolve().parent / "data" / "lyft_udacity"

files = list(root.glob("**/CameraRGB/*.png"))

groups = Counter(
    p.relative_to(root).parts[0]
    for p in files
)

print("各数据文件夹图片数量：")

for name, count in sorted(groups.items()):
    print(name, count)

print("总图片数量：", len(files))
