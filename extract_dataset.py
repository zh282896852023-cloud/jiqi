
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from shutil import copyfileobj

# ZIP 文件位置
zip_path = Path(r"D:\edge下载\archive.zip")

# 自动获取当前项目目录
project_dir = Path(__file__).resolve().parent

# 数据集输出位置
output_dir = project_dir / "data" / "lyft_udacity"

output_dir.mkdir(parents=True, exist_ok=True)

seen = set()
rgb_count = 0
seg_count = 0
duplicate_count = 0

print("开始解压 Lyft-Udacity 数据集...")

with ZipFile(zip_path) as z:
    for info in z.infolist():

        name = info.filename.replace("\\", "/")
        lower = name.lower()

        if info.is_dir() or not lower.endswith(".png"):
            continue

        is_rgb = "/camerargb/" in f"/{lower}"
        is_seg = "/cameraseg/" in f"/{lower}"

        if not (is_rgb or is_seg):
            continue

        # 防止重复解压
        key = name.casefold()

        if key in seen:
            duplicate_count += 1
            continue

        seen.add(key)

        # 防止 ZIP 中存在异常路径
        relative_path = PurePosixPath(name)

        if relative_path.is_absolute() or ".." in relative_path.parts:
            continue

        target = output_dir.joinpath(*relative_path.parts)
        target.parent.mkdir(parents=True, exist_ok=True)

        with z.open(info) as src, target.open("wb") as dst:
            copyfileobj(src, dst)

        if is_rgb:
            rgb_count += 1
        elif is_seg:
            seg_count += 1

print("\n========== 解压完成 ==========")
print("RGB 原图数量：", rgb_count)
print("Seg 标签数量：", seg_count)
print("跳过重复记录：", duplicate_count)
print("总图片数量：", rgb_count + seg_count)
print("保存位置：", output_dir)