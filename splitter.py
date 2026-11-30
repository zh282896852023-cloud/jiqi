"""数据划分：可复现、原子写入、自动备份。"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "datasets" / "split.csv"
META_PATH = ROOT / "datasets" / "split_meta.json"
BACKUP_DIR = ROOT / "datasets" / "backups"
SPLITS = ("train", "val", "test")
TOTAL_EXPECTED = 5000
FIELDNAMES = ["image", "mask", "group", "split"]


def now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(csv_path=CSV_PATH):
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def expected_counts(total, ratios):
    """最大余数法，保证合计等于 total。"""
    raw = {key: total * ratios[key] / 100 for key in SPLITS}
    counts = {key: int(raw[key]) for key in SPLITS}
    remainder = total - sum(counts.values())
    order = sorted(SPLITS, key=lambda key: (-(raw[key] - counts[key]), key))
    for index in range(remainder):
        counts[order[index % len(order)]] += 1
    return counts


def validate_ratios(ratios):
    cleaned = {}
    for key in SPLITS:
        value = ratios.get(key)
        if isinstance(value, bool):
            raise ValueError(f"{key} 比例必须是整数")
        try:
            number = int(value)
        except (TypeError, ValueError):
            raise ValueError(f"{key} 比例必须是整数")
        if number != float(value):
            raise ValueError(f"{key} 比例必须是整数")
        if not 1 <= number <= 98:
            raise ValueError(f"{key} 比例必须在 1–98 之间")
        cleaned[key] = number
    if sum(cleaned.values()) != 100:
        raise ValueError(f"三项比例合计必须为 100，当前为 {sum(cleaned.values())}")
    return cleaned


def validate_dataset(rows, root=ROOT):
    if len(rows) != TOTAL_EXPECTED:
        raise ValueError(f"样本总数应为 {TOTAL_EXPECTED}，实际 {len(rows)}")
    seen = set()
    missing = 0
    for row in rows:
        image = (root / row["image"]).resolve()
        mask = (root / row["mask"]).resolve()
        if not image.is_file() or not mask.is_file():
            missing += 1
        key = str(image)
        if key in seen:
            raise ValueError(f"检测到重复图片：{row['image']}")
        seen.add(key)
    if missing:
        raise ValueError(f"有 {missing} 个图片或标签缺失，无法划分")
    return True


def plan_split(rows, ratios, seed):
    ratios = validate_ratios(ratios)
    counts = expected_counts(len(rows), ratios)
    ordered = sorted(rows, key=lambda row: row["image"])
    rng = random.Random(int(seed))
    order = list(range(len(ordered)))
    rng.shuffle(order)
    assignment = {}
    cursor = 0
    for key in SPLITS:
        for index in order[cursor:cursor + counts[key]]:
            assignment[index] = key
        cursor += counts[key]
    planned = []
    for index, row in enumerate(ordered):
        planned.append({
            "image": row["image"],
            "mask": row["mask"],
            "group": row.get("group", ""),
            "split": assignment[index],
        })
    return planned


def _atomic_write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    delays = (0.02, 0.05, 0.1, 0.2, 0.3)
    for delay in (*delays, None):
        try:
            os.replace(temp, path)
            return
        except OSError as exc:
            if delay is None or getattr(exc, "winerror", None) not in {5, 32}:
                temp.unlink(missing_ok=True)
                raise
            time.sleep(delay)


def current_info():
    rows = read_rows()
    counts = {key: 0 for key in SPLITS}
    group_counts = {}
    for row in rows:
        counts[row["split"]] = counts.get(row["split"], 0) + 1
        group_counts[row.get("group", "未知")] = group_counts.get(row.get("group", "未知"), 0) + 1
    meta = {}
    try:
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        meta = {}
    stat = CSV_PATH.stat()
    info = {
        "counts": counts,
        "total": len(rows),
        "groups": group_counts,
        "sha256": sha256_file(CSV_PATH),
        "updated_at": datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat(timespec="seconds"),
        "meta": meta or None,
        "path": str(CSV_PATH),
    }
    return info


def execute_split(ratios, seed):
    ratios = validate_ratios(ratios)
    rows = read_rows()
    validate_dataset(rows)
    planned = plan_split(rows, ratios, seed)
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    original_sha = sha256_file(CSV_PATH)
    backup = BACKUP_DIR / f"split-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{original_sha[:8]}.csv"
    if not backup.exists():
        backup.write_bytes(CSV_PATH.read_bytes())
    _atomic_write_csv(CSV_PATH, planned)
    counts = {key: sum(1 for row in planned if row["split"] == key) for key in SPLITS}
    meta = {
        "ratios": ratios,
        "seed": int(seed),
        "counts": counts,
        "total": len(planned),
        "sha256": sha256_file(CSV_PATH),
        "previous_sha256": original_sha,
        "backup": str(backup.relative_to(ROOT)),
        "created_at": now_iso(),
        "reproducible": True,
    }
    META_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp = META_PATH.with_name(META_PATH.name + ".tmp")
    temp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, META_PATH)
    return {"counts": counts, "meta": meta, "backup": str(backup)}


def restore_backup(csv_path, meta_path=META_PATH):
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"备份不存在：{path}")
    _atomic_write_csv(CSV_PATH, read_rows(path))
    Path(meta_path).unlink(missing_ok=True)
    return current_info()
