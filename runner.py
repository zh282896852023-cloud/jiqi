from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader, Subset

sys.dont_write_bytecode = True
WORKSPACE = Path(__file__).resolve().parent
ORIGINAL_ROOT = Path(os.environ.get(
    "JIQI_ORIGINAL_ROOT",
    str(WORKSPACE),
)).resolve()
if str(ORIGINAL_ROOT) not in sys.path:
    sys.path.insert(0, str(ORIGINAL_ROOT))

from dataset import LyftSegDataset
from models.unet import UNet

NUM_CLASSES = 13
CLASS_NAMES = [
    ("未标注", "Unlabeled"),
    ("建筑", "Building"),
    ("栅栏", "Fence"),
    ("其他", "Other"),
    ("行人", "Pedestrian"),
    ("杆", "Pole"),
    ("道路标线", "RoadLine"),
    ("道路", "Road"),
    ("人行道", "Sidewalk"),
    ("植被", "Vegetation"),
    ("车辆", "Vehicle"),
    ("墙", "Wall"),
    ("交通标志", "TrafficSign"),
]
PALETTE = np.array([
    (0, 0, 0),
    (70, 70, 70),
    (190, 153, 153),
    (250, 170, 160),
    (220, 20, 60),
    (153, 153, 153),
    (157, 234, 50),
    (128, 64, 128),
    (244, 35, 232),
    (107, 142, 35),
    (0, 0, 142),
    (102, 102, 156),
    (220, 220, 0),
], dtype=np.uint8)
EVENT_PREFIX = "__EVENT__"


def emit(event_type, **payload):
    event = {"type": event_type, **payload}
    print(EVENT_PREFIX + json.dumps(event, ensure_ascii=False), flush=True)


def log(message, level="info"):
    emit("log", message=message, level=level)


def now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def atomic_write_json(path: Path, data):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def atomic_save_checkpoint(path: Path, checkpoint):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as handle:
        torch.save(checkpoint, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def select_device(requested):
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("已指定 CUDA，但当前 PyTorch 未检测到可用 GPU。可改用 auto 或 cpu。")
    if requested == "cpu":
        device = torch.device("cpu")
    elif requested == "cuda" or (requested == "auto" and torch.cuda.is_available()):
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    if device.type == "cuda":
        log(f"计算设备：CUDA · {torch.cuda.get_device_name(0)} · PyTorch {torch.__version__}")
    else:
        log(f"计算设备：CPU · PyTorch {torch.__version__}")
    return device


def limited_dataset(dataset, limit):
    if limit is None or limit >= len(dataset):
        return dataset
    return Subset(dataset, list(range(limit)))


def make_loader(dataset, batch_size, shuffle, device):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )


def train(request, run_dir):
    config = request["config"]
    task_id = request["task_id"]
    device = select_device(config["device"])
    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)

    emit("progress", stage="加载训练集与验证集", progress=1, batch=0, batches=0)
    full_train = LyftSegDataset("train")
    full_val = LyftSegDataset("val")
    train_set = limited_dataset(full_train, config.get("train_limit"))
    val_set = limited_dataset(full_val, config.get("val_limit"))
    train_loader = make_loader(train_set, config["batch_size"], True, device)
    val_loader = make_loader(val_set, config["batch_size"], False, device)
    scope_label = (
        f"快速验证：train 前 {len(train_set)}/{len(full_train)}，val 前 {len(val_set)}/{len(full_val)}"
        if config["quick"] else
        f"完整数据：train {len(train_set)}，val {len(val_set)}"
    )
    log(scope_label)
    log(f"配置：{config['epochs']} 轮，batch={config['batch_size']}，lr={config['learning_rate']:g}，每轮 {len(train_loader)} 个训练批次 + {len(val_loader)} 个验证批次")

    model = UNet(num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=config["learning_rate"])
    best_val_loss = float("inf")
    best_epoch = None
    checkpoint_path = run_dir / "best_unet.pth"
    epochs = config["epochs"]

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_batches = len(train_loader)
        log(f"第 {epoch}/{epochs} 轮 · 训练阶段开始")
        for batch_index, (images, masks) in enumerate(train_loader, start=1):
            images = images.to(device)
            masks = masks.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            emit(
                "progress",
                stage=f"第 {epoch}/{epochs} 轮 · 训练",
                progress=round(((epoch - 1) + 0.5 * batch_index / train_batches) / epochs * 100, 2),
                epoch=epoch,
                epochs=epochs,
                batch=batch_index,
                batches=train_batches,
            )
        train_loss /= train_batches

        model.eval()
        val_loss = 0.0
        val_batches = len(val_loader)
        log(f"第 {epoch}/{epochs} 轮 · 验证阶段开始")
        with torch.no_grad():
            for batch_index, (images, masks) in enumerate(val_loader, start=1):
                images = images.to(device)
                masks = masks.to(device)
                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item()
                emit(
                    "progress",
                    stage=f"第 {epoch}/{epochs} 轮 · 验证",
                    progress=round(((epoch - 1) + 0.5 + 0.5 * batch_index / val_batches) / epochs * 100, 2),
                    epoch=epoch,
                    epochs=epochs,
                    batch=batch_index,
                    batches=val_batches,
                )
        val_loss /= val_batches
        emit("epoch", data={"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        log(f"第 {epoch}/{epochs} 轮完成 · train loss={train_loss:.6f} · val loss={val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
            }
            atomic_save_checkpoint(checkpoint_path, checkpoint)
            metadata = {
                "id": task_id,
                "name": f"{'快速验证' if config['quick'] else '完整训练'} · {task_id}",
                "source": "本工作台训练产物",
                "quick": config["quick"],
                "formal": not config["quick"],
                "available": True,
                "best_epoch": best_epoch,
                "val_loss": best_val_loss,
                "scope_label": scope_label,
                "sample_scope": {"train": len(train_set), "val": len(val_set)},
                "created_at": now_iso(),
                "device": str(device),
                "epochs": epochs,
                "batch_size": config["batch_size"],
                "learning_rate": config["learning_rate"],
                "artifact": str(checkpoint_path.relative_to(WORKSPACE)),
            }
            atomic_write_json(run_dir / "model.json", metadata)
            emit("model_saved", data=metadata)
            log(f"最佳验证损失更新为 {best_val_loss:.6f}，已原子保存：{checkpoint_path}")
        emit("progress", stage=f"第 {epoch}/{epochs} 轮已完成", progress=round(epoch / epochs * 100, 2), epoch=epoch, epochs=epochs, batch=0, batches=0)

    result = {
        "model_id": task_id,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "epochs_completed": epochs,
        "quick": config["quick"],
        "scope_label": scope_label,
        "checkpoint": checkpoint_path.name,
    }
    atomic_write_json(run_dir / "training.json", {"result": result, "metadata": read_model_metadata(run_dir)})
    emit("result", data=result)
    log(("快速验证训练完成；该权重仅用于流程验证，不作为正式模型。" if config["quick"] else "完整训练完成。") + f" 最佳轮次：{best_epoch}，最佳 val loss：{best_val_loss:.6f}")


def read_model_metadata(run_dir):
    path = run_dir / "model.json"
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_preview(run_dir, task_id, sample_number, source_index, source_name, rgb, target, prediction):
    stem = f"sample_{sample_number:03d}"
    rgb_path = run_dir / f"{stem}_rgb.png"
    gt_path = run_dir / f"{stem}_gt.png"
    pred_path = run_dir / f"{stem}_pred.png"
    Image.fromarray(rgb).save(rgb_path)
    Image.fromarray(PALETTE[target]).save(gt_path)
    Image.fromarray(PALETTE[prediction]).save(pred_path)
    base = f"/api/artifacts/{task_id}"
    return {
        "index": int(source_index),
        "name": source_name,
        "rgb": f"{base}/{rgb_path.name}",
        "ground_truth": f"{base}/{gt_path.name}",
        "prediction": f"{base}/{pred_path.name}",
    }


def summarize_confusion(confusion):
    true_positive = np.diag(confusion).astype(np.float64)
    union = confusion.sum(axis=0) + confusion.sum(axis=1) - true_positive
    iou_values = np.divide(
        true_positive,
        union,
        out=np.full(NUM_CLASSES, np.nan, dtype=np.float64),
        where=union > 0,
    )
    per_class = []
    for class_id, (chinese, english) in enumerate(CLASS_NAMES):
        valid = union[class_id] > 0
        per_class.append({
            "id": class_id,
            "name": chinese,
            "english": english,
            "iou": float(iou_values[class_id]) if valid else None,
            "included": bool(valid),
            "union": int(union[class_id]),
        })
    valid_ious = iou_values[union > 0]
    total_pixels = int(confusion.sum())
    return {
        "total_pixels": total_pixels,
        "pixel_accuracy": float(true_positive.sum() / total_pixels) if total_pixels else 0.0,
        "miou": float(valid_ious.mean()) if valid_ious.size else None,
        "evaluated_classes": int(valid_ious.size),
        "per_class": per_class,
    }


def evaluate(request, run_dir):
    config = request["config"]
    task_id = request["task_id"]
    device = select_device(config["device"])
    checkpoint_path = Path(config["model_path"])
    log(f"加载权重：{config['model_name']} · {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "model_state_dict" not in checkpoint:
        raise RuntimeError("checkpoint 中缺少 model_state_dict，无法评估。")
    model = UNet(num_classes=NUM_CLASSES)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model = model.to(device)
    model.eval()
    log(f"model_state_dict 加载成功；权重轮次={checkpoint.get('epoch', '未知')}，记录 val loss={checkpoint.get('val_loss', '未知')}")

    emit("progress", stage="加载 test split", progress=1, batch=0, batches=0)
    full_test = LyftSegDataset("test")
    is_quick = config["mode"] == "quick"
    test_set = limited_dataset(full_test, config["sample_limit"] if is_quick else None)
    test_loader = make_loader(test_set, config["batch_size"], False, device)
    scope_label = f"快速验证：test 前 {len(test_set)}/{len(full_test)} 个真实样本" if is_quick else f"完整测试集：test {len(test_set)}/{len(full_test)} 个样本"
    log(scope_label)

    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    samples = []
    preview_limit = len(test_set) if is_quick else min(6, len(test_set))
    batches = len(test_loader)
    with torch.no_grad():
        for batch_index, (images, masks) in enumerate(test_loader, start=1):
            images_device = images.to(device)
            masks_device = masks.to(device)
            outputs = model(images_device)
            predictions = torch.argmax(outputs, dim=1)
            target_np = masks.numpy().astype(np.int64)
            prediction_np = predictions.cpu().numpy().astype(np.int64)
            encoded = (target_np * NUM_CLASSES + prediction_np).reshape(-1)
            confusion += np.bincount(encoded, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)

            first_sample = (batch_index - 1) * config["batch_size"]
            for offset in range(images.shape[0]):
                sample_number = first_sample + offset
                if sample_number >= preview_limit:
                    continue
                if isinstance(test_set, Subset):
                    source_index = test_set.indices[sample_number]
                else:
                    source_index = sample_number
                source_name = Path(full_test.rows[source_index]["image"]).name
                rgb = (images[offset].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                samples.append(save_preview(
                    run_dir,
                    task_id,
                    sample_number,
                    source_index,
                    source_name,
                    rgb,
                    target_np[offset],
                    prediction_np[offset],
                ))
            emit(
                "progress",
                stage="测试推理与全局混淆矩阵累计",
                progress=round(batch_index / batches * 98, 2),
                batch=batch_index,
                batches=batches,
            )

    summary = summarize_confusion(confusion)
    result = {
        "model_id": config["model_id"],
        "model_name": config["model_name"],
        "mode": config["mode"],
        "quick": is_quick,
        "scope_label": scope_label,
        "sample_count": len(test_set),
        "total_test_count": len(full_test),
        **summary,
        "samples": samples,
        "confusion_matrix": confusion.tolist(),
        "device": str(device),
        "evaluated_at": now_iso(),
    }
    atomic_write_json(run_dir / "evaluation.json", result)
    emit("result", data=result)
    log(f"评估完成：{len(test_set)} 个样本，{summary['total_pixels']:,} 个像素；Pixel Accuracy={summary['pixel_accuracy']:.6f}，mIoU={summary['miou']:.6f}（{summary['evaluated_classes']} 个 union>0 类别）")
    log(f"已生成 {len(samples)} 组真实 RGB / Ground Truth / 预测三联图")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    args = parser.parse_args()
    request_path = Path(args.request)
    with request_path.open("r", encoding="utf-8") as handle:
        request = json.load(handle)
    run_dir = request_path.parent
    try:
        log(f"任务 {request['task_id']} 已启动，工作目录：{run_dir}")
        if request["kind"] == "train":
            train(request, run_dir)
        elif request["kind"] == "evaluate":
            evaluate(request, run_dir)
        else:
            raise ValueError(f"未知任务类型：{request['kind']}")
        return 0
    except Exception as exc:
        details = traceback.format_exc()
        emit("error", error=f"{type(exc).__name__}: {exc}", traceback=details)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
