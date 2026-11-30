from __future__ import annotations

import copy
import csv
import json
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
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parent
ORIGINAL_ROOT = Path(os.environ.get(
    "JIQI_ORIGINAL_ROOT",
    str(ROOT),
)).resolve()
PYTHON = Path(sys.executable)
ORIGINAL_CHECKPOINT = ORIGINAL_ROOT / "checkpoints" / "best_unet.pth"
CSV_PATH = ORIGINAL_ROOT / "datasets" / "split.csv"
JOBS_DIR = ROOT / "jobs"
RUNS_DIR = ROOT / "runs"
MODELS_PATH = ROOT / "models.json"
RUNTIME_PATH = ROOT / "runtime.json"
ASSETS_DIR = ROOT / "assets"
EVENT_PREFIX = "__EVENT__"

# Windows 上读取方短暂占用目标文件时 os.replace 会抛 WinError 5/32，按此间隔有界重试。
WRITE_RETRY_DELAYS = (0.02, 0.04, 0.08, 0.15, 0.15, 0.2, 0.25)
# 进度状态最多每 0.5 秒落盘一次；API 直接读取内存任务，实时性不受影响。
PROGRESS_FLUSH_SECONDS = 0.5


def now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _is_transient_write_error(exc):
    return isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in {5, 32}


def atomic_write_json(path: Path, data):
    """临时文件 + os.replace 原子写入，对 Windows 临时共享占用做有界重试。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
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
    'cuda_available': torch.cuda.is_available(),
    'cuda_version': torch.version.cuda,
    'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
}
if checkpoint.is_file():
    data = torch.load(checkpoint, map_location='cpu', weights_only=True)
    info['checkpoint'] = {
        'epoch': data.get('epoch'),
        'val_loss': data.get('val_loss'),
        'has_model_state_dict': 'model_state_dict' in data,
    }
print('__INFO__' + json.dumps(info))
"""
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        completed = subprocess.run(
            [str(PYTHON), "-B", "-c", code, str(ORIGINAL_CHECKPOINT)],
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
        return {
            "cuda_available": False,
            "gpu_name": None,
            "runtime_error": str(exc),
        }


def inspect_dataset():
    counts = {"train": 0, "val": 0, "test": 0}
    missing = 0
    with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        split = row["split"]
        counts[split] = counts.get(split, 0) + 1
        if not (ORIGINAL_ROOT / row["image"]).is_file() or not (ORIGINAL_ROOT / row["mask"]).is_file():
            missing += 1
    return {"counts": counts, "total": len(rows), "missing_pairs": missing}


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

    def original(self):
        checkpoint = self.runtime.get("checkpoint", {})
        stat = ORIGINAL_CHECKPOINT.stat() if ORIGINAL_CHECKPOINT.is_file() else None
        return {
            "id": "original",
            "name": "原项目 best_unet.pth",
            "source": "原训练项目 · 只读",
            "quick": False,
            "formal": True,
            "available": ORIGINAL_CHECKPOINT.is_file(),
            "best_epoch": checkpoint.get("epoch"),
            "val_loss": checkpoint.get("val_loss"),
            "scope_label": "原训练项目既有权重",
            "created_at": datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat(timespec="seconds") if stat else None,
            "size_bytes": stat.st_size if stat else 0,
            "device": None,
        }

    def list(self):
        with self.lock:
            records = copy.deepcopy(self.models)
        result = [self.original()]
        for item in sorted(records, key=lambda value: value.get("created_at", ""), reverse=True):
            artifact = ROOT / item.get("artifact", "")
            item["available"] = artifact.is_file()
            item["size_bytes"] = artifact.stat().st_size if artifact.is_file() else 0
            result.append(item)
        return result

    def get(self, model_id):
        if model_id == "original":
            model = self.original()
            return model, ORIGINAL_CHECKPOINT
        with self.lock:
            model = next((copy.deepcopy(item) for item in self.models if item.get("id") == model_id), None)
        if model is None:
            return None, None
        return model, (ROOT / model.get("artifact", "")).resolve()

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
        self.process = None
        self.jobs = {}
        for path in JOBS_DIR.glob("*.json"):
            job = read_json(path)
            if not job or not job.get("id"):
                continue
            if job.get("status") in {"running", "queued"}:
                job["status"] = "interrupted"
                job["stage"] = "服务重启，任务中断"
                job["error"] = "HTTP 服务重启时该任务仍在运行；为避免伪造结果，已标记为中断。"
                job["finished_at"] = now_iso()
                atomic_write_json(JOBS_DIR / f"{job['id']}.json", job)
            self.jobs[job["id"]] = job

    def start(self, kind, config):
        with self.lock:
            if self.active_id is not None:
                active = self.jobs.get(self.active_id, {})
                raise RuntimeError(f"任务 {self.active_id} 正在执行（{active.get('stage', '运行中')}），请等待完成后再启动。")
            task_id = f"{kind}-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
            run_dir = RUNS_DIR / task_id
            run_dir.mkdir(parents=True, exist_ok=False)
            job = {
                "id": task_id,
                "kind": kind,
                "title": "模型训练" if kind == "train" else "测试评估",
                "status": "running",
                "stage": "正在启动原项目 Python 环境",
                "created_at": now_iso(),
                "started_at": now_iso(),
                "finished_at": None,
                "progress": 0,
                "epoch": 0,
                "epochs": config.get("epochs", 0),
                "batch": 0,
                "batches": 0,
                "history": [],
                "logs": [],
                "result": None,
                "error": None,
                "traceback": None,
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
            env["JIQI_ORIGINAL_ROOT"] = str(ORIGINAL_ROOT)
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
                            for key in ("stage", "progress", "epoch", "epochs", "batch", "batches"):
                                if key in event:
                                    job[key] = event[key]
                        elif event_type == "epoch":
                            job["history"].append(event.get("data", {}))
                            job["history"] = job["history"][-200:]
                        elif event_type == "model_saved":
                            self.registry.save(event.get("data", {}))
                        elif event_type == "result":
                            job["result"] = event.get("data")
                        elif event_type == "error":
                            job["error"] = event.get("error", "任务执行失败")
                            job["traceback"] = event.get("traceback")
                            self._append_log(job, job["error"], "error")
                    now = time.monotonic()
                    flush_now = (
                        event is not None
                        and event.get("type") in {"epoch", "result", "error", "model_saved"}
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
            if return_code == 0 and not job.get("error"):
                job["status"] = "completed"
                job["stage"] = "已完成"
                job["progress"] = 100
            else:
                job["status"] = "failed"
                job["stage"] = "执行失败"
                if not job.get("error"):
                    job["error"] = f"子进程退出码 {return_code}；请查看日志。"
            job["finished_at"] = now_iso()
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
    server_version = "JiQiWorkbench/1.0"

    def log_message(self, fmt, *args):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {self.client_address[0]} {fmt % args}", flush=True)

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def json_response(self, data, status=200):
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def error(self, status, message):
        self.json_response({"error": message}, status)

    def read_body(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise ValueError("无效的 Content-Length")
        if length <= 0 or length > 1024 * 1024:
            raise ValueError("请求体为空或超过 1 MB")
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
                self.json_response(self.server.overview)
            elif path == "/api/models":
                self.json_response({"models": self.server.registry.list()})
            elif path == "/api/tasks":
                self.json_response({"tasks": self.server.manager.list(), "active": self.server.manager.active()})
            elif path.startswith("/api/tasks/"):
                task_id = path.rsplit("/", 1)[-1]
                job = self.server.manager.get(task_id)
                self.json_response(job) if job else self.error(404, "任务不存在")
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
            body = self.read_body()
            if path == "/api/train":
                config = self.validate_train(body)
                job = self.server.manager.start("train", config)
                self.json_response({"task": job}, 202)
            elif path == "/api/evaluate":
                config = self.validate_evaluation(body)
                job = self.server.manager.start("evaluate", config)
                self.json_response({"task": job}, 202)
            else:
                self.error(404, "路径不存在")
        except ValueError as exc:
            self.error(400, str(exc))
        except RuntimeError as exc:
            self.error(409, str(exc))
        except Exception as exc:
            self.error(500, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")

    def validate_train(self, body):
        def integer(name, default, minimum, maximum):
            try:
                value = int(body.get(name, default))
            except (TypeError, ValueError):
                raise ValueError(f"{name} 必须是整数")
            if not minimum <= value <= maximum:
                raise ValueError(f"{name} 必须在 {minimum}–{maximum} 之间")
            return value

        try:
            learning_rate = float(body.get("learning_rate", 0.001))
        except (TypeError, ValueError):
            raise ValueError("learning_rate 必须是数字")
        if not 0.000001 <= learning_rate <= 1:
            raise ValueError("learning_rate 必须在 0.000001–1 之间")
        device = body.get("device", "auto")
        if device not in {"auto", "cuda", "cpu"}:
            raise ValueError("device 仅支持 auto / cuda / cpu")
        quick = bool(body.get("quick", False))
        counts = self.server.overview["dataset"]["counts"]
        train_limit = integer("train_limit", 4, 1, min(64, counts["train"])) if quick else None
        val_limit = integer("val_limit", 2, 1, min(64, counts["val"])) if quick else None
        return {
            "epochs": integer("epochs", 10, 1, 100),
            "batch_size": integer("batch_size", 2, 1, 16),
            "learning_rate": learning_rate,
            "device": device,
            "quick": quick,
            "train_limit": train_limit,
            "val_limit": val_limit,
        }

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
        test_count = self.server.overview["dataset"]["counts"]["test"]
        if mode == "quick" and not 1 <= sample_limit <= min(32, test_count):
            raise ValueError(f"快速测试样本数必须在 1–{min(32, test_count)} 之间")
        return {
            "model_id": model_id,
            "model_name": model["name"],
            "model_path": str(model_path),
            "device": device,
            "mode": mode,
            "sample_limit": sample_limit if mode == "quick" else test_count,
            "batch_size": 2,
        }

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
        self.serve_file(path, download_name=f"{model_id}-best_unet.pth")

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


def main():
    import argparse

    parser = argparse.ArgumentParser(description="本地道路场景语义分割训练工作台")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    for path in (JOBS_DIR, RUNS_DIR, ASSETS_DIR):
        path.mkdir(parents=True, exist_ok=True)
    if not PYTHON.is_file():
        raise SystemExit(f"原项目 Python 不存在：{PYTHON}")
    if not CSV_PATH.is_file():
        raise SystemExit(f"数据划分文件不存在：{CSV_PATH}")

    print("正在读取真实数据、CUDA 和原 checkpoint……", flush=True)
    runtime = inspect_runtime()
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
    server.overview = {
        "dataset": dataset,
        "runtime": runtime,
        "paths": {
            "original_root": str(ORIGINAL_ROOT),
            "csv": str(CSV_PATH),
            "original_checkpoint": str(ORIGINAL_CHECKPOINT),
            "workspace_runs": str(RUNS_DIR),
        },
        "original_model_available": ORIGINAL_CHECKPOINT.is_file(),
        "num_classes": 13,
        "image_size": [512, 384],
    }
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
