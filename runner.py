from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.optim import SGD, Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR
from torch.utils.data import DataLoader, Subset

sys.dont_write_bytecode = True
WORKSPACE = Path(__file__).resolve().parent
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from dataset import LyftSegDataset
from augmentation import DEFAULT_AUGMENTATION, augmentation_summary, validate_augmentation
from models.factory import build_model, normalize_architecture, resolve_checkpoint_architecture

NUM_CLASSES = 13
IMAGE_SIZE = (512, 384)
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
    event = {"type": event_type, **_jsonable(payload)}
    print(EVENT_PREFIX + json.dumps(event, ensure_ascii=False), flush=True)


def _jsonable(value):
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def log(message, level="info"):
    emit("log", message=message, level=level)


def now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def atomic_write_json(path: Path, data):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(_jsonable(data), handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    _replace_with_retry(temp, path)


def atomic_save_checkpoint(path: Path, checkpoint):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as handle:
        torch.save(checkpoint, handle)
        handle.flush()
        os.fsync(handle.fileno())
    _replace_with_retry(temp, path)


def _replace_with_retry(temp: Path, path: Path):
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


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def make_loader(dataset, batch_size, shuffle, device, seed=0):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=device.type == "cuda",
        generator=generator,
    )


def resolve_best_epoch(checkpoint, history):
    """优先用 checkpoint 的 best_epoch；旧权重缺失时按历史最小验证损失推断。"""
    best_epoch = checkpoint.get("best_epoch")
    if best_epoch is None:
        candidates = [row for row in history or [] if isinstance(row.get("val_loss"), (int, float))]
        if candidates:
            best_epoch = min(candidates, key=lambda row: row["val_loss"]).get("epoch")
    if best_epoch is None:
        best_epoch = checkpoint.get("epoch")
    return best_epoch


def build_optimizer(config, model):
    name = config["optimizer"]
    if name == "adam":
        return Adam(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    if name == "adamw":
        return AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    return SGD(
        model.parameters(),
        lr=config["learning_rate"],
        momentum=config["momentum"],
        weight_decay=config["weight_decay"],
    )


def build_scheduler(config, optimizer, total_epochs):
    name = config["scheduler"]
    if name == "none":
        return None
    if name == "step":
        return StepLR(optimizer, step_size=config["step_size"], gamma=config["gamma"])
    if name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=config["t_max"] or total_epochs, eta_min=config["eta_min"])
    return ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config["plateau_factor"],
        patience=config["plateau_patience"],
    )


def scheduler_signature(config):
    """签名包含优化器类型：优化器切换后必须重建 scheduler，不能沿用旧状态。"""
    signature = {"name": config["scheduler"], "optimizer": config["optimizer"]}
    if config["scheduler"] == "step":
        signature.update(step_size=config["step_size"], gamma=config["gamma"])
    elif config["scheduler"] == "cosine":
        signature.update(t_max=config["t_max"], eta_min=config["eta_min"])
    elif config["scheduler"] == "plateau":
        signature.update(factor=config["plateau_factor"], patience=config["plateau_patience"])
    return signature


def move_optimizer_state(optimizer, device):
    """checkpoint 以 CPU 载入，恢复后需把 momentum/exp_avg 等状态迁到训练设备。"""
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if torch.is_tensor(value):
                state[key] = value.to(device)


def current_lr(optimizer):
    return float(optimizer.param_groups[0]["lr"])


def step_scheduler(scheduler, val_loss):
    if scheduler is None:
        return
    if isinstance(scheduler, ReduceLROnPlateau):
        scheduler.step(val_loss)
    else:
        scheduler.step()


def rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    if not state:
        return
    try:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if torch.cuda.is_available() and state.get("cuda"):
            torch.cuda.set_rng_state_all(state["cuda"])
        log("已恢复随机数状态（Python / NumPy / Torch / CUDA）")
    except Exception as exc:
        log(f"随机数状态恢复失败，已忽略：{exc}", "error")


def checkpoint_payload(epoch, model, optimizer, scheduler, config, history, best_val_loss, val_loss, split, paused=False, best_epoch=None):
    return {
        "epoch": epoch,
        "completed_epoch": epoch,
        "best_epoch": best_epoch if best_epoch is not None else epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "optimizer_name": config["optimizer"],
        "scheduler_name": config["scheduler"],
        "scheduler_signature": scheduler_signature(config),
        "architecture": config["architecture"],
        "num_classes": NUM_CLASSES,
        "val_loss": val_loss,
        "best_val_loss": best_val_loss,
        "history": history,
        "config": config,
        "split_sha256": split.get("sha256"),
        "split_counts": split.get("counts"),
        "augmentation": config.get("augmentation") or dict(DEFAULT_AUGMENTATION),
        "rng": rng_state(),
        "paused": paused,
        "updated_at": now_iso(),
    }


def checkpoint_names(architecture):
    return {
        "best": f"best_{architecture}.pth",
        "last": f"last_{architecture}.pth",
    }


def model_metadata(task_id, config, architecture, split, best_epoch, best_val_loss, scope_label, sample_scope, run_dir, cp_names, resumed_from=None):
    total_target = config.get("target_epochs") or config["epochs"]
    return {
        "id": task_id,
        "name": f"{'快速验证' if config['quick'] else '训练'} · {architecture} · {task_id}",
        "source": "本工作台训练产物",
        "quick": config["quick"],
        "formal": not config["quick"],
        "available": True,
        "architecture": architecture,
        "best_epoch": best_epoch,
        "val_loss": best_val_loss,
        "scope_label": scope_label,
        "sample_scope": sample_scope,
        "created_at": now_iso(),
        "device": config.get("device_label"),
        "epochs": total_target,
        "target_epochs": total_target,
        "batch_size": config["batch_size"],
        "learning_rate": config["learning_rate"],
        "optimizer": config["optimizer"],
        "weight_decay": config["weight_decay"],
        "scheduler": config["scheduler"],
        "resumed_from": resumed_from,
        "split": {"sha256": split.get("sha256"), "counts": split.get("counts")},
        "split_sha256": split.get("sha256"),
        "split_counts": split.get("counts"),
        "augmentation": config.get("augmentation") or dict(DEFAULT_AUGMENTATION),
        "artifact": str((run_dir / cp_names["best"]).relative_to(WORKSPACE)),
        "last_artifact": str((run_dir / cp_names["last"]).relative_to(WORKSPACE)),
    }


def train(request, run_dir):
    config = request["config"]
    task_id = request["task_id"]
    architecture = normalize_architecture(config.get("architecture"))
    split = config.get("split") or {}
    config["augmentation"] = validate_augmentation(config.get("augmentation"))
    split_csv = Path(config["split_csv"])
    if not split_csv.is_file():
        raise RuntimeError(f"划分快照不存在：{split_csv}")
    from splitter import sha256_file

    if split.get("sha256") and sha256_file(split_csv) != split["sha256"]:
        raise RuntimeError("划分快照校验失败：任务绑定的 split 与快照文件不一致")

    device = select_device(config["device"])
    config["device_label"] = str(device)
    seed = int(config.get("seed", 42))
    seed_everything(seed)
    log(f"随机种子：{seed}；架构：{architecture}")

    emit("progress", stage="加载训练集与验证集", progress=1, batch=0, batches=0)
    full_train = LyftSegDataset("train", csv_path=split_csv, augmentation=config["augmentation"])
    full_val = LyftSegDataset("val", csv_path=split_csv)
    log(f"数据增强（仅训练集）：{augmentation_summary(config['augmentation'])}；验证集保持原样")
    train_set = limited_dataset(full_train, config.get("train_limit"))
    val_set = limited_dataset(full_val, config.get("val_limit"))
    train_loader = make_loader(train_set, config["batch_size"], True, device, seed)
    val_loader = make_loader(val_set, config["batch_size"], False, device, seed)
    scope_label = (
        f"快速验证：train 前 {len(train_set)}/{len(full_train)}，val 前 {len(val_set)}/{len(full_val)}"
        if config["quick"] else
        f"完整数据：train {len(train_set)}，val {len(val_set)}"
    )
    log(scope_label)
    log(f"优化器 {config['optimizer']} · lr={config['learning_rate']:g} · weight_decay={config['weight_decay']:g} · "
        f"调度器 {config['scheduler']} · 梯度裁剪 {config['grad_clip'] if config['grad_clip'] else '关闭'}")
    if config.get("early_stopping", {}).get("enabled"):
        es = config["early_stopping"]
        log(f"早停已启用：patience={es['patience']}，min_delta={es['min_delta']:g}（验证损失连续无改善即提前结束）")
    else:
        log("早停未启用")

    resume = config.get("resume")
    model = build_model(architecture, NUM_CLASSES)
    optimizer = build_optimizer(config, model)
    start_epoch = 0
    history = []
    best_val_loss = float("inf")
    best_epoch = None
    resumed_from = None
    if resume:
        source = Path(resume["checkpoint"])
        if not source.is_file():
            raise RuntimeError(f"续训 checkpoint 不存在：{source}")
        checkpoint = torch.load(source, map_location="cpu", weights_only=False)
        checkpoint_arch = resolve_checkpoint_architecture(checkpoint)
        if checkpoint_arch != architecture:
            raise RuntimeError(f"架构不兼容：目标 {architecture}，checkpoint 为 {checkpoint_arch}")
        if int(checkpoint.get("num_classes", NUM_CLASSES)) != NUM_CLASSES:
            raise RuntimeError("checkpoint 类别数与当前数据不兼容")
        if checkpoint.get("split_sha256") and checkpoint["split_sha256"] != split.get("sha256"):
            raise RuntimeError("数据划分不兼容：续训必须使用该任务原始划分快照")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        start_epoch = int(checkpoint.get("completed_epoch") or checkpoint.get("epoch") or 0)
        history = list(checkpoint.get("history") or [])
        best_val_loss = float(checkpoint.get("best_val_loss", checkpoint.get("val_loss", float("inf"))))
        best_epoch = resolve_best_epoch(checkpoint, history)
        resumed_from = resume.get("source_task_id")
        restore_rng_state(checkpoint.get("rng"))
        if checkpoint.get("optimizer_name") == config["optimizer"] and checkpoint.get("optimizer_state_dict"):
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            for group in optimizer.param_groups:
                group["lr"] = config["learning_rate"]
                group["weight_decay"] = config["weight_decay"]
                if "momentum" in group:
                    group["momentum"] = config["momentum"]
            move_optimizer_state(optimizer, device)
            detail = f"新学习率 {config['learning_rate']:g}"
            if config["optimizer"] == "sgd":
                detail += f"、momentum {config['momentum']:g}"
            log(f"优化器状态已恢复（{config['optimizer']}），{detail}、weight_decay {config['weight_decay']:g} 已生效")
        else:
            log(f"优化器已切换：{checkpoint.get('optimizer_name') or '未知'} → {config['optimizer']}，重建优化器状态", "info")
        log(f"从 {source.name} 续训：已完成 {start_epoch} 轮，历史 {len(history)} 条，最佳 val loss={best_val_loss:.6f}")

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    total_target = int(config.get("target_epochs") or config["epochs"])
    if total_target <= start_epoch:
        raise RuntimeError(f"目标总轮数 {total_target} 必须大于已完成轮数 {start_epoch}")
    scheduler = build_scheduler(config, optimizer, total_target)
    if resume:
        checkpoint = checkpoint if "checkpoint" in locals() else None
        saved_signature = (checkpoint or {}).get("scheduler_signature")
        if config["scheduler"] == "none":
            log("调度器：未启用")
        elif scheduler is not None and saved_signature == scheduler_signature(config) and (checkpoint or {}).get("scheduler_state_dict"):
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            log(f"调度器 {config['scheduler']} 状态继续")
        else:
            log(f"调度器 {config['scheduler']} 已重建（参数或类型变化）")

    cp_names = checkpoint_names(architecture)
    best_path = run_dir / cp_names["best"]
    last_path = run_dir / cp_names["last"]
    if resume:
        source_best = Path(resume.get("source_best") or "")
        if source_best.is_file() and not best_path.exists():
            best_path.write_bytes(source_best.read_bytes())
            log(f"已复制旧任务最优权重到新任务目录：{best_path.name}（旧任务保持不变）")
            metadata = model_metadata(
                task_id, config, architecture, split, best_epoch, best_val_loss, scope_label,
                {"train": len(train_set), "val": len(val_set)}, run_dir, cp_names, resumed_from,
            )
            atomic_write_json(run_dir / "model.json", metadata)
            emit("model_saved", data=metadata)

    pause_path = run_dir / "pause.request"
    early = config.get("early_stopping") or {"enabled": False}
    no_improve = 0
    epochs_planned = total_target - start_epoch
    stop_reason = "completed"
    progress_base = start_epoch

    for epoch in range(start_epoch + 1, total_target + 1):
        if pause_path.exists():
            stop_reason = "paused"
            break
        model.train()
        train_loss = 0.0
        train_batches = len(train_loader)
        log(f"第 {epoch}/{total_target} 轮 · 训练阶段开始（lr={current_lr(optimizer):.6g}）")
        for batch_index, (images, masks) in enumerate(train_loader, start=1):
            images = images.to(device)
            masks = masks.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            if config["grad_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            optimizer.step()
            train_loss += loss.item()
            emit(
                "progress",
                stage=f"第 {epoch}/{total_target} 轮 · 训练",
                progress=round((epoch - 1 - progress_base + 0.5 * batch_index / train_batches) / epochs_planned * 100, 2),
                epoch=epoch,
                epochs=total_target,
                batch=batch_index,
                batches=train_batches,
            )
        train_loss /= train_batches

        model.eval()
        val_loss = 0.0
        val_batches = len(val_loader)
        log(f"第 {epoch}/{total_target} 轮 · 验证阶段开始")
        with torch.no_grad():
            for batch_index, (images, masks) in enumerate(val_loader, start=1):
                images = images.to(device)
                masks = masks.to(device)
                outputs = model(images)
                val_loss += criterion(outputs, masks).item()
                emit(
                    "progress",
                    stage=f"第 {epoch}/{total_target} 轮 · 验证",
                    progress=round((epoch - 1 - progress_base + 0.5 + 0.5 * batch_index / val_batches) / epochs_planned * 100, 2),
                    epoch=epoch,
                    epochs=total_target,
                    batch=batch_index,
                    batches=val_batches,
                )
        val_loss /= val_batches
        learning_rate = current_lr(optimizer)
        step_scheduler(scheduler, val_loss)
        next_lr = current_lr(optimizer)
        emit("epoch", data={
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": learning_rate,
            "next_lr": next_lr,
        })
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": learning_rate,
            "next_lr": next_lr,
        })
        log(f"第 {epoch}/{total_target} 轮完成 · train loss={train_loss:.6f} · val loss={val_loss:.6f} · lr={learning_rate:.6g}")

        min_delta = float(early.get("min_delta", 0)) if early.get("enabled") else 0.0
        improved = val_loss < best_val_loss - min_delta
        if improved:
            best_val_loss = val_loss
            best_epoch = epoch
            no_improve = 0
            atomic_save_checkpoint(
                best_path,
                checkpoint_payload(epoch, model, optimizer, scheduler, config, history, best_val_loss, val_loss, split, paused=False, best_epoch=best_epoch),
            )
            emit("checkpoint_saved", data={"epoch": epoch, "name": best_path.name, "kind": "best", "saved_at": now_iso()})
            metadata = model_metadata(
                task_id, config, architecture, split, best_epoch, best_val_loss, scope_label,
                {"train": len(train_set), "val": len(val_set)}, run_dir, cp_names, resumed_from,
            )
            atomic_write_json(run_dir / "model.json", metadata)
            emit("model_saved", data=metadata)
            log(f"最佳验证损失更新为 {best_val_loss:.6f}，已原子保存 {best_path.name}")
        else:
            no_improve += 1
            if early.get("enabled"):
                log(f"验证损失未改善（{no_improve}/{early['patience']}）")

        atomic_save_checkpoint(
            last_path,
            checkpoint_payload(epoch, model, optimizer, scheduler, config, history, best_val_loss, val_loss, split, paused=False, best_epoch=best_epoch),
        )
        interval = config.get("checkpoint_interval", 0)
        if interval and epoch % interval == 0:
            periodic = run_dir / f"epoch_{epoch:04d}.pth"
            atomic_save_checkpoint(
                periodic,
                checkpoint_payload(epoch, model, optimizer, scheduler, config, history, best_val_loss, val_loss, split, paused=False, best_epoch=best_epoch),
            )
            log(f"定期 checkpoint 已保存：{periodic.name}")
            emit("checkpoint_saved", data={"epoch": epoch, "name": periodic.name, "kind": "periodic", "saved_at": now_iso()})

        emit("progress", stage=f"第 {epoch}/{total_target} 轮已完成",
             progress=round((epoch - progress_base) / epochs_planned * 100, 2),
             epoch=epoch, epochs=total_target, batch=0, batches=0)

        if early.get("enabled") and no_improve >= int(early["patience"]):
            stop_reason = "early_stopping"
            log(f"早停触发：验证损失连续 {no_improve} 轮未改善（min_delta={min_delta:g}）")
            break
        if pause_path.exists():
            stop_reason = "paused"
            break

    completed_epoch = int(history[-1]["epoch"]) if history else start_epoch
    if stop_reason == "paused":
        atomic_save_checkpoint(
            last_path,
            checkpoint_payload(completed_epoch, model, optimizer, scheduler, config, history, best_val_loss,
                               history[-1]["val_loss"] if history else float("inf"), split, paused=True, best_epoch=best_epoch),
        )
        result = {
            "model_id": task_id,
            "architecture": architecture,
            "paused": True,
            "completed_epoch": completed_epoch,
            "target_epochs": total_target,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "history": history,
            "checkpoint": last_path.name,
            "scope_label": scope_label,
            "quick": config["quick"],
            "split": {"sha256": split.get("sha256"), "counts": split.get("counts")},
        }
        atomic_write_json(run_dir / "training.json", {"result": result, "metadata": read_model_metadata(run_dir)})
        emit("paused", data=result)
        log("已在安全边界暂停并保存 last checkpoint；可修改参数后继续训练。")
        return

    result = {
        "model_id": task_id,
        "architecture": architecture,
        "paused": False,
        "completed_epoch": completed_epoch,
        "target_epochs": total_target,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "history": history,
        "stopped_reason": stop_reason,
        "checkpoint": cp_names["best"],
        "last_checkpoint": cp_names["last"],
        "scope_label": scope_label,
        "quick": config["quick"],
        "resumed_from": resumed_from,
        "split": {"sha256": split.get("sha256"), "counts": split.get("counts")},
    }
    atomic_write_json(run_dir / "training.json", {"result": result, "metadata": read_model_metadata(run_dir)})
    emit("result", data=result)
    if stop_reason == "early_stopping":
        log(f"训练因早停结束：完成 {completed_epoch} 轮，最佳第 {best_epoch} 轮，val loss={best_val_loss:.6f}")
    else:
        log(("快速验证训练完成；该权重仅用于流程验证，不作为正式模型。" if config["quick"] else "训练完成。")
            + f" 完成 {completed_epoch} 轮，最佳第 {best_epoch} 轮，val loss={best_val_loss:.6f}")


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


def load_checkpoint_model(path, device, expected_architecture=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if "model_state_dict" not in checkpoint:
        raise RuntimeError("checkpoint 中缺少 model_state_dict，无法加载。")
    architecture = resolve_checkpoint_architecture(checkpoint)
    if expected_architecture and normalize_architecture(expected_architecture) != architecture:
        raise RuntimeError(f"架构不兼容：权重为 {architecture}，请求为 {expected_architecture}")
    model = build_model(architecture, NUM_CLASSES)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device), checkpoint, architecture


def evaluate(request, run_dir):
    config = request["config"]
    task_id = request["task_id"]
    device = select_device(config["device"])
    checkpoint_path = Path(config["model_path"])
    log(f"加载权重：{config['model_name']} · {checkpoint_path}")
    model, checkpoint, architecture = load_checkpoint_model(
        checkpoint_path, device, config.get("expected_architecture") or config.get("architecture")
    )
    model.eval()
    log(f"架构 {architecture} · model_state_dict 加载成功；权重轮次={checkpoint.get('epoch', '未知')}，"
        f"记录 val loss={checkpoint.get('val_loss', '未知')}")

    split_csv = Path(config["split_csv"])
    from splitter import sha256_file

    split_sha = sha256_file(split_csv)
    split = config.get("split") or {}
    if split.get("sha256") and split_sha != split["sha256"]:
        raise RuntimeError("划分快照校验失败：评估任务绑定的 split 与快照文件不一致")

    emit("progress", stage="加载 test split", progress=1, batch=0, batches=0)
    full_test = LyftSegDataset("test", csv_path=split_csv)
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
                    run_dir, task_id, sample_number, source_index, source_name,
                    rgb, target_np[offset], prediction_np[offset],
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
        "architecture": architecture,
        "mode": config["mode"],
        "quick": is_quick,
        "scope_label": scope_label,
        "sample_count": len(test_set),
        "total_test_count": len(full_test),
        **summary,
        "samples": samples,
        "confusion_matrix": confusion.tolist(),
        "device": str(device),
        "split": {"sha256": split_sha, "counts": split.get("counts")},
        "split_sha256": split_sha,
        "evaluated_at": now_iso(),
    }
    atomic_write_json(run_dir / "evaluation.json", result)
    emit("result", data=result)
    log(f"评估完成：{len(test_set)} 个样本，{summary['total_pixels']:,} 个像素；"
        f"Pixel Accuracy={summary['pixel_accuracy']:.6f}，mIoU={summary['miou']:.6f}"
        f"（{summary['evaluated_classes']} 个 union>0 类别）")
    log(f"已生成 {len(samples)} 组真实 RGB / Ground Truth / 预测三联图")


def predict(request, run_dir):
    config = request["config"]
    emit("progress", stage="模型加载", progress=15, phase="model")
    device = select_device(config.get("device", "auto"))
    checkpoint_path = Path(config["model_path"])
    model, checkpoint, architecture = load_checkpoint_model(
        checkpoint_path, device, config.get("expected_architecture") or config.get("architecture")
    )
    model.eval()
    log(f"模型加载完成：{config['model_name']} · 架构 {architecture}")

    emit("progress", stage="图片预处理与推理", progress=45, phase="inference")
    image_path = Path(config["image_path"])
    if not image_path.is_file():
        raise RuntimeError("上传图片不存在")
    if image_path.stat().st_size > config.get("max_bytes", 10 * 1024 * 1024):
        raise RuntimeError("图片大小超过 10 MB")
    with Image.open(image_path) as image:
        image.load()
        original = image.convert("RGB")
    original_size = original.size
    resized = original.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    emit("progress", stage="模型推理", progress=60, phase="inference")
    started = time.perf_counter()
    with torch.no_grad():
        logits = model(tensor)
        prediction = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.int64)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - started) * 1000

    emit("progress", stage="结果生成", progress=80, phase="result")
    colored = PALETTE[prediction]
    base_pixels = np.asarray(resized, dtype=np.float32)
    overlay = (base_pixels * 0.45 + colored.astype(np.float32) * 0.55).round().astype(np.uint8)

    original_path = run_dir / "original.png"
    input_path = run_dir / "input_512x384.png"
    prediction_path = run_dir / "prediction.png"
    overlay_path = run_dir / "overlay_055.png"
    original.save(original_path)
    resized.save(input_path)
    Image.fromarray(colored).save(prediction_path)
    Image.fromarray(overlay).save(overlay_path)

    counts = np.bincount(prediction.reshape(-1), minlength=NUM_CLASSES)
    ratios = counts / max(1, counts.sum())
    distribution = sorted(
        [
            {"id": index, "name": CLASS_NAMES[index][0], "ratio": float(ratios[index])}
            for index in range(NUM_CLASSES) if counts[index] > 0
        ],
        key=lambda item: item["ratio"],
        reverse=True,
    )
    base = f"/api/artifacts/{run_dir.name}"
    result = {
        "task_id": run_dir.name,
        "model_id": config.get("model_id"),
        "model_name": config["model_name"],
        "architecture": architecture,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "original_size": {"width": original_size[0], "height": original_size[1]},
        "inference_size": {"width": IMAGE_SIZE[0], "height": IMAGE_SIZE[1]},
        "inference_ms": round(elapsed_ms, 2),
        "device": str(device),
        "distribution": distribution[:8],
        "images": {
            "original": f"{base}/{original_path.name}",
            "input": f"{base}/input_512x384.png",
            "prediction": f"{base}/{prediction_path.name}",
            "overlay": f"{base}/{overlay_path.name}",
        },
        "created_at": now_iso(),
    }
    atomic_write_json(run_dir / "prediction.json", result)
    emit("progress", stage="结果生成完成", progress=95, phase="result")
    emit("result", data=result)
    log(f"预测完成：{original_size[0]}×{original_size[1]}，推理 {elapsed_ms:.1f} ms，架构 {architecture}")
    log("已保存原图、着色预测和 55% 叠加图；透明度可在页面调整。")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    args = parser.parse_args()
    request_path = Path(args.request)
    with request_path.open("r", encoding="utf-8") as handle:
        request = json.load(handle)
    run_dir = request_path.parent
    try:
        log(f"任务 {request.get('task_id') or run_dir.name} 已启动，工作目录：{run_dir}")
        kind = request["kind"]
        if kind == "train":
            train(request, run_dir)
        elif kind == "evaluate":
            evaluate(request, run_dir)
        elif kind == "predict":
            predict(request, run_dir)
        else:
            raise ValueError(f"未知任务类型：{kind}")
        return 0
    except Exception as exc:
        details = traceback.format_exc()
        emit("error", error=f"{type(exc).__name__}: {exc}", traceback=details)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
