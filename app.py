from __future__ import annotations

import base64
import copy
import csv
import io
import json
import math
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import splitter
import deviceinfo
from augmentation import augmentation_enabled, augmentation_summary, validate_augmentation

ROOT = Path(__file__).resolve().parent
ARCHITECTURE_IDS = ("unet", "deeplabv3plus", "fcn")
PYTHON = Path(sys.executable)
CHECKPOINTS_DIR = ROOT / "checkpoints"
DEFAULT_CHECKPOINT = CHECKPOINTS_DIR / "best_unet.pth"
CSV_PATH = ROOT / "datasets" / "split.csv"
JOBS_DIR = ROOT / "jobs"
RUNS_DIR = ROOT / "runs"
MODELS_PATH = ROOT / "models.json"
AUGMENTATION_PATH = ROOT / "datasets" / "augmentation.json"
RUNTIME_PATH = ROOT / "runtime.json"
ASSETS_DIR = ROOT / "assets"
EVENT_PREFIX = "__EVENT__"

# Windows 上读取方短暂占用目标文件时 os.replace 会抛 WinError 5/32，按此间隔有界重试。
WRITE_RETRY_DELAYS = (0.02, 0.04, 0.08, 0.15, 0.15, 0.2, 0.25)
# 进度状态最多每 0.5 秒落盘一次；API 直接读取内存任务，实时性不受影响。
PROGRESS_FLUSH_SECONDS = 0.5
MAX_IMAGE_BYTES = 10 * 1024 * 1024


def now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def normalize_architecture(value):
    key = str(value or "unet").strip().lower()
    if key not in ARCHITECTURE_IDS:
        raise ValueError(f"不支持的架构：{value}；可选 {', '.join(ARCHITECTURE_IDS)}")
    return key


def _is_transient_write_error(exc):
    return isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in {5, 32}


def json_safe(value):
    """严格 JSON：NaN / Infinity 不作为字面量输出，避免浏览器 JSON.parse 失败。"""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def atomic_write_json(path: Path, data):
    """临时文件 + os.replace 原子写入，对 Windows 临时共享占用做有界重试。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(json_safe(data), handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    last_error = None
    for delay in (*WRITE_RETRY_DELAYS, None):
        try:
            os.replace(temp, path)
            return
        except OSError as exc:
            if delay is None or not _is_transient_write_error(exc):
                last_error = exc
                break
            time.sleep(delay)
    try:
        temp.unlink(missing_ok=True)
    except OSError:
        pass
    raise last_error


def load_augmentation():
    return validate_augmentation(read_json(AUGMENTATION_PATH, None))


def augmentation_state():
    config = load_augmentation()
    stat = AUGMENTATION_PATH.stat() if AUGMENTATION_PATH.is_file() else None
    return {
        "config": config,
        "enabled": augmentation_enabled(config),
        "summary": augmentation_summary(config),
        "updated_at": datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat(timespec="seconds") if stat else None,
        "path": str(AUGMENTATION_PATH),
        "scope": "仅训练集；验证、测试与图片预测不增强",
    }


def read_json(path: Path, default=None):
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return default


def inspect_runtime():
    code = r"""
import json, torch
from pathlib import Path
checkpoint = Path(__import__('sys').argv[1])
info = {
    'python_version': __import__('sys').version.split()[0],
    'torch_version': torch.__version__,
    'torchvision_version': __import__('torchvision').__version__,
    'cuda_available': torch.cuda.is_available(),
    'cuda_version': torch.version.cuda,
    'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
}
from models.factory import describe_architectures
info['architectures'] = describe_architectures()
if checkpoint.is_file():
    try:
        with checkpoint.open('rb') as handle:
            if handle.read(80).startswith(b'version https://git-lfs.github.com/spec/v1'):
                raise ValueError('Git LFS pointer: actual checkpoint weights have not been downloaded')
        data = torch.load(checkpoint, map_location='cpu', weights_only=False)
        info['checkpoint'] = {
            'epoch': data.get('epoch'),
            'val_loss': data.get('val_loss'),
            'architecture': data.get('architecture') or 'unet',
            'has_model_state_dict': 'model_state_dict' in data,
        }
    except Exception as exc:
        info['checkpoint_error'] = str(exc)
print('__INFO__' + json.dumps(info))
"""
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        completed = subprocess.run(
            [str(PYTHON), "-B", "-c", code, str(DEFAULT_CHECKPOINT)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=90,
            env=env,
            cwd=str(ROOT),
        )
        if completed.returncode != 0:
            raise RuntimeError((completed.stdout + "\n" + completed.stderr).strip())
        line = next(line for line in completed.stdout.splitlines() if line.startswith("__INFO__"))
        return json.loads(line[len("__INFO__"):])
    except Exception as exc:
        return {"cuda_available": False, "gpu_name": None, "runtime_error": str(exc)}


def inspect_dataset():
    info = splitter.current_info()
    missing = 0
    with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if not (ROOT / row["image"]).is_file() or not (ROOT / row["mask"]).is_file():
                missing += 1
    return {
        "counts": info["counts"],
        "total": info["total"],
        "missing_pairs": missing,
        "sha256": info["sha256"],
        "updated_at": info["updated_at"],
        "split_meta": info["meta"],
    }


def snapshot_split(config, run_dir):
    """把当前划分复制到任务目录，任务从此只读自己的快照。"""
    destination = run_dir / "split_snapshot.csv"
    destination.write_bytes(CSV_PATH.read_bytes())
    info = splitter.current_info()
    config["split"] = {
        "sha256": info["sha256"],
        "counts": info["counts"],
        "total": info["total"],
        "source": "datasets/split.csv",
    }
    config["split_csv"] = str(destination)


def snapshot_training(config, run_dir):
    """训练启动时同时固化划分与当前已应用的增强配置。"""
    snapshot_split(config, run_dir)
    config["augmentation"] = load_augmentation()
    atomic_write_json(run_dir / "augmentation.json", config["augmentation"])


def copy_split_snapshot(source_run_dir, config, run_dir):
    source = Path(source_run_dir) / "split_snapshot.csv"
    if not source.is_file():
        raise ValueError("来源任务缺少划分快照，无法续训")
    destination = run_dir / "split_snapshot.csv"
    destination.write_bytes(source.read_bytes())
    rows = splitter.read_rows(destination)
    counts = {key: 0 for key in ("train", "val", "test")}
    for row in rows:
        if row.get("split") in counts:
            counts[row["split"]] += 1
    config["split"] = {
        "sha256": splitter.sha256_file(destination),
        "counts": counts,
        "total": len(rows),
        "source": f"resume:{source_run_dir}",
    }
    config["split_csv"] = str(destination)


class ModelRegistry:
    def __init__(self, runtime):
        self.lock = threading.Lock()
        self.runtime = runtime
        stored = read_json(MODELS_PATH, [])
        if isinstance(stored, dict):
            stored = stored.get("models", [])
        self.models = stored if isinstance(stored, list) else []
        self.recover()

    def recover(self):
        known = {item.get("id") for item in self.models}
        changed = False
        for metadata_path in RUNS_DIR.glob("*/model.json"):
            metadata = read_json(metadata_path)
            if metadata and metadata.get("id") not in known:
                self.models.append(metadata)
                known.add(metadata.get("id"))
                changed = True
        if changed:
            atomic_write_json(MODELS_PATH, self.models)

    def normalize(self, item):
        record = copy.deepcopy(item)
        record["architecture"] = normalize_architecture(record.get("architecture"))
        record["architecture_name"] = next(
            (entry["name"] for entry in self.architectures if entry["id"] == record["architecture"]),
            record["architecture"],
        )
        artifact = ROOT / record.get("artifact", "")
        record["available"] = artifact.is_file()
        record["size_bytes"] = artifact.stat().st_size if artifact.is_file() else 0
        return record

    @property
    def architectures(self):
        return self.runtime.get("architectures") or describe_architectures()

    def original(self):
        checkpoint = self.runtime.get("checkpoint", {})
        stat = DEFAULT_CHECKPOINT.stat() if DEFAULT_CHECKPOINT.is_file() else None
        return {
            "id": "original",
            "name": "既有 U-Net 权重 best_unet.pth",
            "source": "工作区 checkpoints 目录 · 只读",
            "quick": False,
            "formal": True,
            "available": DEFAULT_CHECKPOINT.is_file() and not self.runtime.get("checkpoint_error"),
            "architecture": "unet",
            "architecture_name": "U-Net",
            "best_epoch": checkpoint.get("epoch"),
            "val_loss": checkpoint.get("val_loss"),
            "scope_label": "工作区既有权重（兼容旧格式）",
            "created_at": datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat(timespec="seconds") if stat else None,
            "size_bytes": stat.st_size if stat else 0,
            "device": None,
        }

    def list(self):
        with self.lock:
            records = copy.deepcopy(self.models)
        result = [self.original()]
        for item in sorted(records, key=lambda value: value.get("created_at", ""), reverse=True):
            result.append(self.normalize(item))
        return result

    def get(self, model_id):
        if model_id == "original":
            return self.original(), DEFAULT_CHECKPOINT
        with self.lock:
            model = next((copy.deepcopy(item) for item in self.models if item.get("id") == model_id), None)
        if model is None:
            return None, None
        return self.normalize(model), (ROOT / model.get("artifact", "")).resolve()

    def save(self, metadata):
        with self.lock:
            self.models = [item for item in self.models if item.get("id") != metadata.get("id")]
            self.models.append(copy.deepcopy(metadata))
            atomic_write_json(MODELS_PATH, self.models)


class TaskManager:
    def __init__(self, registry):
        self.lock = threading.Lock()
        self.registry = registry
        self.active_id = None
        self.external_busy = None
        self.process = None
        self.jobs = {}
        for path in JOBS_DIR.glob("*.json"):
            job = read_json(path)
            if not job or not job.get("id"):
                continue
            if job.get("status") in {"running", "queued"}:
                job["status"] = "interrupted"
                job["stage"] = "服务重启，任务中断"
                job["error"] = (
                    "HTTP 服务重启时预测仍在运行；为避免伪造结果，已标记为中断，请重新上传图片。"
                    if job.get("kind") == "predict" else
                    "HTTP 服务重启时该任务仍在运行；为避免伪造结果，已标记为中断。可从 last checkpoint 续训。"
                )
                job["finished_at"] = now_iso()
                atomic_write_json(JOBS_DIR / f"{job['id']}.json", job)
            self.jobs[job["id"]] = job

    def busy_reason(self):
        if self.active_id:
            active = self.jobs.get(self.active_id, {})
            return f"任务 {self.active_id} 正在执行（{active.get('stage', '运行中')}）"
        if self.external_busy:
            return f"{self.external_busy} 正在使用计算资源"
        return None

    def acquire_external(self, label):
        with self.lock:
            if self.active_id is not None or self.external_busy is not None:
                raise RuntimeError(self.busy_reason() or "计算资源被占用")
            self.external_busy = label

    def release_external(self):
        with self.lock:
            self.external_busy = None

    def start(self, kind, config, prepare=None):
        with self.lock:
            if self.active_id is not None or self.external_busy is not None:
                raise RuntimeError(self.busy_reason() + "，请等待完成后再启动。")
            task_id = f"{kind}-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
            run_dir = RUNS_DIR / task_id
            run_dir.mkdir(parents=True, exist_ok=False)
            if prepare is not None:
                prepare(config, run_dir)
            job = {
                "id": task_id,
                "kind": kind,
                "title": {"train": "模型训练", "evaluate": "测试评估", "predict": "图片预测"}.get(kind, kind),
                "status": "running",
                "stage": "上传图片已接收并校验" if kind == "predict" else "正在启动本地 Python 环境",
                "phase": "upload" if kind == "predict" else None,
                "created_at": now_iso(),
                "started_at": now_iso(),
                "finished_at": None,
                "progress": 5 if kind == "predict" else 0,
                "checkpoints": [],
                "epoch": int((config.get("resume") or {}).get("completed_epoch") or 0),
                "epochs": config.get("target_epochs") or config.get("epochs", 0),
                "batch": 0,
                "batches": 0,
                "pause_requested": False,
                "history": copy.deepcopy(config.get("initial_history") or []),
                "logs": [],
                "result": None,
                "error": None,
                "traceback": None,
                "architecture": config.get("architecture"),
                "config": config,
            }
            self.jobs[task_id] = job
            atomic_write_json(JOBS_DIR / f"{task_id}.json", job)
            request_path = run_dir / "request.json"
            request = {"task_id": task_id, "kind": kind, "config": config}
            atomic_write_json(request_path, request)
            env = os.environ.copy()
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONUNBUFFERED"] = "1"
            try:
                process = subprocess.Popen(
                    [str(PYTHON), "-B", str(ROOT / "runner.py"), "--request", str(request_path)],
                    cwd=str(ROOT),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
            except Exception:
                self.jobs.pop(task_id, None)
                raise
            self.active_id = task_id
            self.process = process
            thread = threading.Thread(target=self._monitor, args=(task_id, process), daemon=True)
            thread.start()
            return copy.deepcopy(job)

    def request_pause(self, task_id):
        with self.lock:
            if self.active_id != task_id:
                raise ValueError("只有当前正在运行的任务可以暂停")
            job = self.jobs.get(task_id)
            if not job or job.get("kind") != "train":
                raise ValueError("只有训练任务支持暂停")
            if job.get("pause_requested"):
                return copy.deepcopy(job)
            job["pause_requested"] = True
            job["stage"] = "暂停请求已提交，将在本轮结束的安全边界保存"
            pause_file = RUNS_DIR / task_id / "pause.request"
            pause_file.write_text(now_iso(), encoding="utf-8")
            atomic_write_json(JOBS_DIR / f"{task_id}.json", job)
            return copy.deepcopy(job)

    def _append_log(self, job, message, level="info"):
        job.setdefault("logs", []).append({"time": now_iso(), "level": level, "message": str(message)})
        job["logs"] = job["logs"][-600:]

    def _write_job(self, task_id, job):
        try:
            atomic_write_json(JOBS_DIR / f"{task_id}.json", job)
            return True
        except Exception as exc:
            with self.lock:
                self._append_log(job, f"任务状态落盘暂时失败，内存状态保留：{exc}", "error")
            return False

    def _monitor(self, task_id, process):
        job = self.jobs[task_id]
        return_code = None
        last_flush = 0.0
        try:
            for raw_line in process.stdout:
                line = raw_line.rstrip("\r\n")
                if not line:
                    continue
                event = None
                if line.startswith(EVENT_PREFIX):
                    try:
                        event = json.loads(line[len(EVENT_PREFIX):])
                    except json.JSONDecodeError:
                        pass
                with self.lock:
                    if event is None:
                        self._append_log(job, line)
                    else:
                        event_type = event.get("type")
                        if event_type == "log":
                            self._append_log(job, event.get("message", ""), event.get("level", "info"))
                        elif event_type == "progress":
                            for key in ("stage", "progress", "epoch", "epochs", "batch", "batches", "phase"):
                                if key in event:
                                    job[key] = event[key]
                        elif event_type == "checkpoint_saved":
                            job.setdefault("checkpoints", []).append(event.get("data", {}))
                            job["checkpoints"] = job["checkpoints"][-100:]
                        elif event_type == "epoch":
                            job["history"].append(event.get("data", {}))
                            job["history"] = job["history"][-400:]
                        elif event_type == "model_saved":
                            self.registry.save(event.get("data", {}))
                            job["model_id"] = event.get("data", {}).get("id")
                        elif event_type == "result":
                            job["result"] = event.get("data")
                        elif event_type == "paused":
                            job["result"] = event.get("data")
                            job["status"] = "paused"
                            job["stage"] = "已暂停并保存"
                            job["finished_at"] = now_iso()
                        elif event_type == "error":
                            job["error"] = event.get("error", "任务执行失败")
                            job["traceback"] = event.get("traceback")
                            self._append_log(job, job["error"], "error")
                    now = time.monotonic()
                    flush_now = (
                        event is not None
                        and event.get("type") in {"epoch", "result", "error", "model_saved", "paused", "checkpoint_saved"}
                    ) or now - last_flush >= PROGRESS_FLUSH_SECONDS
                    if flush_now:
                        last_flush = now
                if flush_now:
                    self._write_job(task_id, job)
            return_code = process.wait()
        except Exception as exc:
            return_code = -1
            with self.lock:
                job["error"] = f"任务监控失败：{exc}"
                job["traceback"] = traceback.format_exc()
            try:
                process.terminate()
                process.wait(timeout=10)
            except Exception:
                pass
        with self.lock:
            if job.get("status") == "paused":
                pass
            elif return_code == 0 and not job.get("error"):
                job["status"] = "completed"
                job["stage"] = "已完成"
                job["progress"] = 100
            else:
                job["status"] = "failed"
                job["stage"] = "执行失败"
                if not job.get("error"):
                    job["error"] = f"子进程退出码 {return_code}；请查看日志。"
            job["finished_at"] = job.get("finished_at") or now_iso()
        try:
            if not self._write_job(task_id, job):
                with self.lock:
                    job["error"] = (job.get("error") or "任务已结束。") + "；终态写入磁盘失败，请查看日志。"
                self._write_job(task_id, job)
        finally:
            with self.lock:
                if self.active_id == task_id:
                    self.active_id = None
                    self.process = None

    def list(self):
        with self.lock:
            return [copy.deepcopy(job) for job in sorted(self.jobs.values(), key=lambda item: item["created_at"], reverse=True)]

    def get(self, task_id):
        with self.lock:
            job = self.jobs.get(task_id)
            return copy.deepcopy(job) if job else None

    def active(self):
        with self.lock:
            return copy.deepcopy(self.jobs.get(self.active_id)) if self.active_id else None


class WorkbenchServer(ThreadingHTTPServer):
    daemon_threads = True


class Handler(BaseHTTPRequestHandler):
    server_version = "JiQiWorkbench/2.0"

    def log_message(self, fmt, *args):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {self.client_address[0]} {fmt % args}", flush=True)

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def json_response(self, data, status=200):
        payload = json.dumps(json_safe(data), ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def error(self, status, message):
        self.json_response({"error": message}, status)

    def read_body(self, max_bytes=1024 * 1024):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise ValueError("无效的 Content-Length")
        if length <= 0 or length > max_bytes:
            raise ValueError(f"请求体为空或超过 {max_bytes // (1024 * 1024)} MB")
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"JSON 解析失败：{exc}")
        if not isinstance(data, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return data

    def do_GET(self):
        path = unquote(urlsplit(self.path).path)
        try:
            if path == "/api/overview":
                self.json_response(self.server.overview())
            elif path == "/api/architectures":
                self.json_response({"architectures": self.server.architectures, "default": "unet"})
            elif path == "/api/split":
                self.json_response(splitter.current_info())
            elif path == "/api/augmentation":
                self.json_response(augmentation_state())
            elif path == "/api/device":
                query = parse_qs(urlsplit(self.path).query)
                force = str(query.get("force", ["0"])[0]).lower() in {"1", "true", "yes"}
                self.json_response(self.server.device(force))
            elif path == "/api/models":
                self.json_response({"models": self.server.registry.list()})
            elif path == "/api/tasks":
                self.json_response({
                    "tasks": self.server.manager.list(),
                    "active": self.server.manager.active(),
                    "external": self.server.manager.external_busy,
                })
            elif re.fullmatch(r"/api/tasks/[^/]+/checkpoints", path):
                task_id = path.split("/")[3]
                job = self.server.manager.get(task_id)
                if not job or job.get("kind") != "train":
                    self.error(404, "训练任务不存在")
                else:
                    self.json_response({"task_id": task_id, "checkpoints": list_task_checkpoints(task_id)})
            elif path.startswith("/api/tasks/"):
                task_id = path.rsplit("/", 1)[-1]
                job = self.server.manager.get(task_id)
                self.json_response(job) if job else self.error(404, "任务不存在")
            elif path == "/api/predictions":
                self.json_response({"predictions": list_predictions()})
            elif path.startswith("/api/artifacts/"):
                self.serve_artifact(path)
            elif path.startswith("/api/models/") and path.endswith("/download"):
                model_id = path[len("/api/models/"):-len("/download")].strip("/")
                self.download_model(model_id)
            elif path in {"/", "/index.html"}:
                self.serve_file(ROOT / "index.html")
            elif path.startswith("/assets/"):
                name = path[len("/assets/"):]
                candidate = (ASSETS_DIR / name).resolve()
                if candidate.parent != ASSETS_DIR.resolve() or not candidate.is_file():
                    self.error(404, "静态资源不存在")
                else:
                    self.serve_file(candidate)
            else:
                self.error(404, "路径不存在")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            self.error(500, f"{type(exc).__name__}: {exc}")

    def do_POST(self):
        path = unquote(urlsplit(self.path).path)
        try:
            if path == "/api/predict":
                body = self.read_body(MAX_IMAGE_BYTES * 2)
                result = self.handle_predict(body)
                self.json_response(result, 202 if body.get("async") else 200)
                return
            body = self.read_body()
            if path == "/api/train":
                config = self.validate_train(body)
                job = self.server.manager.start("train", config, prepare=snapshot_training)
                self.json_response({"task": job}, 202)
            elif path == "/api/evaluate":
                config = self.validate_evaluation(body)
                job = self.server.manager.start("evaluate", config, prepare=snapshot_split)
                self.json_response({"task": job}, 202)
            elif path == "/api/split/execute":
                result = self.handle_split(body)
                self.json_response(result)
            elif path == "/api/augmentation":
                config = validate_augmentation(body)
                atomic_write_json(AUGMENTATION_PATH, config)
                self.json_response(augmentation_state())
            elif re.fullmatch(r"/api/tasks/[^/]+/pause", path):
                task_id = path.split("/")[3]
                job = self.server.manager.request_pause(task_id)
                self.json_response({"task": job})
            elif re.fullmatch(r"/api/tasks/[^/]+/resume", path):
                task_id = path.split("/")[3]
                config = self.validate_resume(task_id, body)
                job = self.server.manager.start("train", config, prepare=lambda cfg, run_dir: self.prepare_resume(task_id, cfg, run_dir))
                self.json_response({"task": job}, 202)
            else:
                self.error(404, "路径不存在")
        except ValueError as exc:
            self.error(400, str(exc))
        except RuntimeError as exc:
            self.error(409, str(exc))
        except Exception as exc:
            self.error(500, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")

    # ---------- 训练 / 评估校验 ----------
    def _integer(self, body, name, default, minimum, maximum):
        try:
            value = int(body.get(name, default))
        except (TypeError, ValueError):
            raise ValueError(f"{name} 必须是整数")
        if not minimum <= value <= maximum:
            raise ValueError(f"{name} 必须在 {minimum}–{maximum} 之间")
        return value

    def _float(self, body, name, default, minimum, maximum):
        try:
            value = float(body.get(name, default))
        except (TypeError, ValueError):
            raise ValueError(f"{name} 必须是数字")
        if not math.isfinite(value) or not minimum <= value <= maximum:
            raise ValueError(f"{name} 必须是 {minimum}–{maximum} 之间的有限数值")
        return value

    def _training_options(self, body):
        architecture = normalize_architecture(body.get("architecture"))
        optimizer = str(body.get("optimizer", "adam")).lower()
        if optimizer not in {"adam", "adamw", "sgd"}:
            raise ValueError("优化器仅支持 adam / adamw / sgd")
        scheduler = str(body.get("scheduler", "none")).lower()
        if scheduler not in {"none", "step", "cosine", "plateau"}:
            raise ValueError("调度器仅支持 none / step / cosine / plateau")
        early_body = body.get("early_stopping") or {}
        early_enabled = bool(early_body.get("enabled", False))
        early = {
            "enabled": early_enabled,
            "patience": self._integer(early_body, "patience", 3, 1, 50),
            "min_delta": self._float(early_body, "min_delta", 0.0, 0.0, 100.0),
        }
        options = {
            "architecture": architecture,
            "batch_size": self._integer(body, "batch_size", 2, 1, 16),
            "learning_rate": self._float(body, "learning_rate", 0.001, 1e-6, 1.0),
            "device": body.get("device", "auto"),
            "optimizer": optimizer,
            "momentum": self._float(body, "momentum", 0.9, 0.0, 0.999),
            "weight_decay": self._float(body, "weight_decay", 0.0, 0.0, 1.0),
            "scheduler": scheduler,
            "step_size": self._integer(body, "step_size", 5, 1, 100),
            "gamma": self._float(body, "gamma", 0.5, 0.0001, 1.0),
            "t_max": self._integer(body, "t_max", 0, 0, 200),
            "eta_min": self._float(body, "eta_min", 0.0, 0.0, 1.0),
            "plateau_factor": self._float(body, "plateau_factor", 0.5, 0.0001, 1.0),
            "plateau_patience": self._integer(body, "plateau_patience", 2, 1, 50),
            "checkpoint_interval": self._integer(body, "checkpoint_interval", 0, 0, 100),
            "grad_clip": self._float(body, "grad_clip", 0.0, 0.0, 100.0),
            "early_stopping": early,
            "seed": self._integer(body, "seed", 42, 0, 2 ** 31 - 1),
        }
        if options["device"] not in {"auto", "cuda", "cpu"}:
            raise ValueError("device 仅支持 auto / cuda / cpu")
        return options

    def validate_train(self, body):
        options = self._training_options(body)
        quick = bool(body.get("quick", False))
        info = splitter.current_info()
        counts = info["counts"]
        if options["scheduler"] == "cosine" and options["t_max"] == 0:
            options["t_max"] = int(body.get("epochs", 10))
        if quick:
            train_limit = self._integer(body, "train_limit", 4, 1, min(64, counts["train"]))
            val_limit = self._integer(body, "val_limit", 2, 1, min(64, counts["val"]))
        else:
            train_limit = None
            val_limit = None
        epochs = self._integer(body, "epochs", 10, 1, 100)
        config = {
            **options,
            "epochs": epochs,
            "target_epochs": epochs,
            "quick": quick,
            "train_limit": train_limit,
            "val_limit": val_limit,
            "resume": None,
        }
        return config

    def validate_resume(self, task_id, body):
        source = self.server.manager.get(task_id)
        if not source:
            raise ValueError("来源任务不存在")
        if source.get("kind") != "train":
            raise ValueError("只有训练任务可以续训")
        source_config = source.get("config") or {}
        if source.get("status") not in {"paused", "completed", "failed", "interrupted"}:
            raise ValueError("任务仍在运行，不能续训")
        run_dir = RUNS_DIR / task_id
        architecture = normalize_architecture(source_config.get("architecture"))
        last_path = run_dir / f"last_{architecture}.pth"
        best_path = run_dir / f"best_{architecture}.pth"
        checkpoint = choose_resume_checkpoint(run_dir, architecture, body.get("checkpoint"))
        if not checkpoint.is_file():
            raise ValueError("来源任务没有可续训的 checkpoint（需要 last 或 best 权重）")
        history = source.get("history") or []
        result = source.get("result") or {}
        completed = int(result.get("completed_epoch") or (history[-1]["epoch"] if history else 0))
        if checkpoint.name.startswith("epoch_"):
            completed = int(checkpoint.stem.split("_")[1])
        elif checkpoint.name.startswith("best_"):
            completed = int(result.get("best_epoch") or completed)
        history = [item for item in history if int(item.get("epoch") or 0) <= completed]
        body = dict(body)
        body.setdefault("architecture", architecture)
        options = self._training_options(body)
        if options["architecture"] != architecture:
            raise ValueError(f"架构不兼容：来源任务为 {architecture}，不支持切换到 {options['architecture']}")
        additional = self._integer(body, "epochs", 3, 1, 100)
        config = {
            **options,
            "epochs": additional,
            "target_epochs": completed + additional,
            "quick": bool(source_config.get("quick")),
            "train_limit": source_config.get("train_limit"),
            "val_limit": source_config.get("val_limit"),
            "augmentation": validate_augmentation(source_config.get("augmentation")),
            "initial_history": history[-400:],
            "resume": {
                "source_task_id": task_id,
                "checkpoint": str(checkpoint),
                "source_best": str(best_path) if best_path.is_file() else None,
                "source_run_dir": str(run_dir),
                "completed_epoch": completed,
            },
        }
        return config

    def prepare_resume(self, task_id, config, run_dir):
        copy_split_snapshot(RUNS_DIR / task_id, config, run_dir)
        # 续训固定继承来源任务的增强快照，不读取之后可能修改的全局配置。
        config["augmentation"] = validate_augmentation(config.get("augmentation"))
        atomic_write_json(run_dir / "augmentation.json", config["augmentation"])

    def validate_evaluation(self, body):
        model_id = str(body.get("model_id", "original"))
        model, model_path = self.server.registry.get(model_id)
        if model is None or not model.get("available") or not model_path.is_file():
            raise ValueError("所选模型不存在或权重文件不可用")
        device = body.get("device", "auto")
        if device not in {"auto", "cuda", "cpu"}:
            raise ValueError("device 仅支持 auto / cuda / cpu")
        mode = body.get("mode", "quick")
        if mode not in {"quick", "full"}:
            raise ValueError("mode 仅支持 quick / full")
        try:
            sample_limit = int(body.get("sample_limit", 4))
        except (TypeError, ValueError):
            raise ValueError("sample_limit 必须是整数")
        test_count = splitter.current_info()["counts"]["test"]
        if mode == "quick" and not 1 <= sample_limit <= min(32, test_count):
            raise ValueError(f"快速测试样本数必须在 1–{min(32, test_count)} 之间")
        return {
            "model_id": model_id,
            "model_name": model["name"],
            "model_path": str(model_path),
            "architecture": model.get("architecture"),
            "expected_architecture": model.get("architecture"),
            "device": device,
            "mode": mode,
            "sample_limit": sample_limit if mode == "quick" else test_count,
            "batch_size": 2,
        }

    # ---------- 划分 / 预测 ----------
    def handle_split(self, body):
        if self.server.manager.busy_reason():
            raise RuntimeError("训练或评估运行中，不能重新划分数据集")
        ratios = {key: body.get(key) for key in ("train", "val", "test")}
        ratios = splitter.validate_ratios(ratios)
        try:
            seed = int(body.get("seed", 42))
        except (TypeError, ValueError):
            raise ValueError("seed 必须是整数")
        if not 0 <= seed <= 2 ** 31 - 1:
            raise ValueError("seed 必须在 0–2147483647 之间")
        result = splitter.execute_split(ratios, seed)
        self.server.dataset = inspect_dataset()
        return {"split": splitter.current_info(), **result}

    def validate_prediction(self, body):
        model_id = str(body.get("model_id", "original"))
        model, model_path = self.server.registry.get(model_id)
        if model is None or not model.get("available") or not model_path.is_file():
            raise ValueError("所选模型不存在或权重文件不可用")
        encoded = body.get("image") or ""
        if not isinstance(encoded, str) or not encoded:
            raise ValueError("缺少上传图片数据")
        if encoded.startswith("data:"):
            encoded = encoded.split(",", 1)[-1]
        try:
            raw = base64.b64decode(encoded, validate=True)
        except Exception:
            raise ValueError("图片 base64 解码失败")
        if not raw:
            raise ValueError("图片内容为空")
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError("图片大小超过 10 MB")
        from PIL import Image

        try:
            with Image.open(io.BytesIO(raw)) as probe:
                probe.verify()
            with Image.open(io.BytesIO(raw)) as image:
                fmt = (image.format or "").upper()
                width, height = image.size
                image.convert("RGB").load()
        except Exception as exc:
            raise ValueError(f"图片解码失败：{exc}")
        if fmt not in {"PNG", "JPEG"}:
            raise ValueError(f"仅支持 PNG / JPEG，当前为 {fmt or '未知'}")
        if width < 8 or height < 8 or width * height > 40_000_000:
            raise ValueError(f"图片尺寸不合法：{width}×{height}")

        try:
            opacity = float(body.get("opacity", 0.55))
        except (TypeError, ValueError):
            raise ValueError("opacity 必须是数字")
        if not math.isfinite(opacity) or not 0 <= opacity <= 1:
            raise ValueError("opacity 必须在 0–1 之间")
        device = body.get("device", "auto")
        if device not in {"auto", "cuda", "cpu"}:
            raise ValueError("device 仅支持 auto / cuda / cpu")
        config = {
            "model_id": model_id,
            "model_name": model["name"],
            "model_path": str(model_path),
            "expected_architecture": model.get("architecture"),
            "device": device,
            "max_bytes": MAX_IMAGE_BYTES,
        }
        return config, raw, ("upload.png" if fmt == "PNG" else "upload.jpg"), opacity

    @staticmethod
    def prepare_prediction_files(config, run_dir, raw, image_name):
        image_path = run_dir / image_name
        image_path.write_bytes(raw)
        config["image_path"] = str(image_path)

    def handle_predict(self, body):
        config, raw, image_name, opacity = self.validate_prediction(body)
        if body.get("async"):
            job = self.server.manager.start(
                "predict", config,
                prepare=lambda cfg, run_dir: self.prepare_prediction_files(cfg, run_dir, raw, image_name),
            )
            return {"async": True, "task": job}

        # 兼容既有同步调用：不带 async 的请求仍直接返回 prediction 结果。
        task_id = f"predict-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        run_dir = RUNS_DIR / task_id
        run_dir.mkdir(parents=True, exist_ok=False)
        self.prepare_prediction_files(config, run_dir, raw, image_name)
        request = {"task_id": task_id, "kind": "predict", "config": config}
        request_path = run_dir / "request.json"
        atomic_write_json(request_path, request)
        self.server.manager.acquire_external(f"图片预测 {task_id}")
        try:
            env = os.environ.copy()
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONUNBUFFERED"] = "1"
            completed = subprocess.run(
                [str(PYTHON), "-B", str(ROOT / "runner.py"), "--request", str(request_path)],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=180,
            )
        finally:
            self.server.manager.release_external()
        if completed.returncode != 0:
            tail = "\n".join((completed.stdout or "").splitlines()[-12:])
            raise RuntimeError(f"推理失败（退出码 {completed.returncode}）：{tail}")
        result = read_json(run_dir / "prediction.json")
        if not result:
            raise RuntimeError("推理进程未产出结果文件")
        result["opacity"] = opacity
        result["model_id"] = config["model_id"]
        return result

    # ---------- 文件 ----------
    def serve_artifact(self, path):
        relative = path[len("/api/artifacts/"):]
        parts = relative.split("/")
        if len(parts) != 2 or not re.fullmatch(r"[a-z]+-[0-9-]+-[a-f0-9]+", parts[0]):
            self.error(404, "产物路径无效")
            return
        task_dir = (RUNS_DIR / parts[0]).resolve()
        candidate = (task_dir / parts[1]).resolve()
        if candidate.parent != task_dir or not candidate.is_file():
            self.error(404, "产物不存在")
            return
        self.serve_file(candidate)

    def download_model(self, model_id):
        model, path = self.server.registry.get(model_id)
        if model is None or not path or not path.is_file():
            self.error(404, "模型或权重文件不存在")
            return
        self.serve_file(path, download_name=f"{model_id}-best.pth")

    def serve_file(self, path: Path, download_name=None):
        content_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type in {"application/javascript", "application/json"}:
            content_type += "; charset=utf-8"
        size = path.stat().st_size
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(size))
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.end_headers()
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                self.wfile.write(chunk)


def list_task_checkpoints(task_id):
    """列出任务目录中允许续训的真实 checkpoint，供页面重载后恢复选择。"""
    records = []
    run_dir = RUNS_DIR / task_id
    for path in run_dir.glob("*.pth"):
        if not re.fullmatch(r"(?:best|last)_(?:unet|deeplabv3plus|fcn)\.pth|epoch_\d{4}\.pth", path.name):
            continue
        kind = "periodic" if path.name.startswith("epoch_") else path.name.split("_", 1)[0]
        epoch = int(path.stem.split("_")[1]) if kind == "periodic" else None
        stat = path.stat()
        records.append({
            "name": path.name, "kind": kind, "epoch": epoch,
            "size_bytes": stat.st_size,
            "updated_at": datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat(timespec="seconds"),
        })
    order = {"last": 0, "best": 1, "periodic": 2}
    return sorted(records, key=lambda item: (order[item["kind"]], -(item["epoch"] or 0)))


def choose_resume_checkpoint(run_dir, architecture, requested=None):
    """沿用 resume 流程，但允许显式选择 last、best 或定期 checkpoint。"""
    default = run_dir / f"last_{architecture}.pth"
    if not default.is_file():
        default = run_dir / f"best_{architecture}.pth"
    name = str(requested or "").strip()
    if not name:
        return default
    if Path(name).name != name or not re.fullmatch(
        rf"(?:best|last)_{re.escape(architecture)}\.pth|epoch_\d{{4}}\.pth", name
    ):
        raise ValueError("checkpoint 名称不合法或与任务架构不匹配")
    checkpoint = run_dir / name
    if not checkpoint.is_file():
        raise ValueError(f"所选 checkpoint 不存在：{name}")
    return checkpoint


def list_predictions(limit=12):
    records = []
    for path in RUNS_DIR.glob("predict-*/prediction.json"):
        record = read_json(path)
        if record:
            records.append(record)
    records.sort(key=lambda item: item.get("created_at", ""), reverse=True)
    return records[:limit]


def main():
    import argparse

    parser = argparse.ArgumentParser(description="本地道路场景语义分割训练工作台")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    for path in (JOBS_DIR, RUNS_DIR, ASSETS_DIR, CHECKPOINTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
    if not CSV_PATH.is_file():
        raise SystemExit(f"数据划分文件不存在：{CSV_PATH}")

    print("正在读取真实数据、CUDA、架构与既有 checkpoint……", flush=True)
    runtime = inspect_runtime()
    architectures = runtime.get("architectures") or []
    if not architectures:
        raise SystemExit(f"架构信息读取失败：{runtime.get('runtime_error') or '未知错误'}")
    dataset = inspect_dataset()
    registry = ModelRegistry(runtime)
    manager = TaskManager(registry)
    server = None
    for port in range(args.port, args.port + 20):
        try:
            server = WorkbenchServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    if server is None:
        raise SystemExit("5000–5019 端口均不可用")
    server.registry = registry
    server.manager = manager
    server.architectures = architectures
    server.dataset = dataset

    def overview():
        info = splitter.current_info()
        dataset_info = dict(server.dataset)
        dataset_info.update({
            "counts": info["counts"],
            "total": info["total"],
            "sha256": info["sha256"],
            "updated_at": info["updated_at"],
            "split_meta": info["meta"],
        })
        return {
            "dataset": dataset_info,
            "runtime": runtime,
            "paths": {
                "root": str(ROOT),
                "csv": str(CSV_PATH),
                "checkpoint": str(DEFAULT_CHECKPOINT),
                "runs": str(RUNS_DIR),
            },
            "original_model_available": DEFAULT_CHECKPOINT.is_file() and not runtime.get("checkpoint_error"),
            "num_classes": 13,
            "image_size": [512, 384],
            "architectures": architectures,
            "split": info,
            "augmentation": augmentation_state(),
        }

    server.overview = overview
    # 设备信息独立采集与缓存，不触碰已加载的权重或模型实例。
    server.device = lambda force=False: deviceinfo.collect_device_info(runtime, force=force)
    actual_port = server.server_address[1]
    atomic_write_json(RUNTIME_PATH, {
        "url": f"http://127.0.0.1:{actual_port}",
        "port": actual_port,
        "pid": os.getpid(),
        "started_at": now_iso(),
    })
    print(f"\n道路场景语义分割训练工作台：http://127.0.0.1:{actual_port}\n仅监听本机；按 Ctrl+C 停止。\n", flush=True)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
