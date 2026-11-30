"""Restore the original image and label pairs from the shared dataset archives."""
import csv
from pathlib import Path
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parent


def main():
    with (ROOT / "datasets" / "split.csv").open(encoding="utf-8-sig", newline="") as source:
        required = {row[key] for row in csv.DictReader(source) for key in ("image", "mask")}

    missing = {name for name in required if not (ROOT / name).is_file()}
    if not missing:
        print(f"数据就绪：{len(required):,} 个 RGB / Seg 文件。")
        return

    for group in "ABCDE":
        prefix = f"data/lyft_udacity/data{group}/"
        group_missing = {name for name in missing if name.startswith(prefix)}
        if not group_missing:
            continue
        archive_dir = ROOT / "dataset-archives"
        archives = sorted(archive_dir.glob(f"data{group}-*.zip"))
        if not archives:
            archives = [archive_dir / f"data{group}.zip"]
        restored = set()
        for archive in archives:
            try:
                with ZipFile(archive) as bundle:
                    for name in sorted(group_missing.intersection(bundle.namelist())):
                        content = bundle.read(name)
                        target = ROOT / name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(content)
                        restored.add(name)
            except (FileNotFoundError, BadZipFile) as exc:
                raise SystemExit(f"无法读取 {archive.name}。请先运行 git lfs pull。") from exc
        if group_missing.difference(restored):
            raise SystemExit(f"data{group} 的数据包不完整。请先运行 git lfs pull。")
        missing.difference_update(group_missing)

    if missing:
        raise SystemExit(f"仍有 {len(missing)} 个数据文件缺失。")
    print(f"数据就绪：{len(required):,} 个 RGB / Seg 文件。")


if __name__ == "__main__":
    main()
