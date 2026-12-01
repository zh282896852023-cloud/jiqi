"""训练计算设备信息采集。

仅采集硬件与运行环境字段：不读取序列号、用户名、主机名。
Windows 使用系统自带 CIM（PowerShell），其他平台按标准库降级；
任一来源不可用时返回 None 并在 unavailable 中说明，绝不写死型号或容量。
"""

import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

CACHE_TTL_SECONDS = 30
POWERSHELL_TIMEOUT = 12
NVIDIA_SMI_TIMEOUT = 8

_lock = threading.Lock()
_cache = {"at": 0.0, "data": None}

_WINDOWS_SCRIPT = r"""
$ErrorActionPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$cs = Get-CimInstance Win32_ComputerSystem | Select-Object -First 1
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$os = Get-CimInstance Win32_OperatingSystem | Select-Object -First 1
# Win32_VideoController 在本机会枚举驱动耗时十余秒，显卡改由 nvidia-smi 轻量读取。
[ordered]@{
  manufacturer = $cs.Manufacturer
  model = $cs.Model
  cpu_model = $cpu.Name
  physical_cores = $cpu.NumberOfCores
  logical_threads = $cpu.NumberOfLogicalProcessors
  ram_bytes = $cs.TotalPhysicalMemory
  os_name = $os.Caption
  os_version = $os.Version
  os_arch = $os.OSArchitecture
} | ConvertTo-Json -Compress
"""


def format_bytes(value):
    """人类可读容量；无有效数值时返回 None，由前端显示“未提供”。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if value <= 0:
        return None
    units = ("B", "KB", "MB", "GB", "TB", "PB")
    size = float(value)
    index = 0
    while size >= 1024 and index < len(units) - 1:
        size /= 1024
        index += 1
    precision = 0 if index <= 1 else 1
    return f"{size:.{precision}f} {units[index]}"


def _run(command, timeout):
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def _collect_windows():
    """通过系统 CIM 读取整机信息；失败返回 None。"""
    if not sys.platform.startswith("win"):
        return None
    try:
        completed = _run(
            ["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", _WINDOWS_SCRIPT],
            POWERSHELL_TIMEOUT,
        )
        output = (completed.stdout or "").strip()
        if completed.returncode != 0 or not output:
            return None
        start = output.find("{")
        return json.loads(output[start:]) if start >= 0 else None
    except Exception:
        return None


def _collect_posix(unavailable):
    """Linux / macOS 标准库降级读取。"""
    info = {}
    system = platform.system()
    try:
        info["os_name"] = f"{system} {platform.release()}".strip()
        info["os_version"] = platform.version()
        info["os_arch"] = platform.machine() or None
    except Exception:
        unavailable.append("操作系统")

    if system == "Darwin":
        for key, command, target in (
            ("cpu_model", ["sysctl", "-n", "machdep.cpu.brand_string"], "CPU 型号"),
            ("physical_cores", ["sysctl", "-n", "hw.physicalcpu"], "物理核心"),
            ("logical_threads", ["sysctl", "-n", "hw.logicalcpu"], "逻辑线程"),
            ("ram_bytes", ["sysctl", "-n", "hw.memsize"], "物理内存"),
        ):
            try:
                value = _run(command, 5).stdout.strip()
                info[key] = int(value) if key != "cpu_model" else value
            except Exception:
                unavailable.append(target)
    elif system == "Linux":
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            try:
                text = cpuinfo.read_text(encoding="utf-8", errors="replace")
                match = re.search(r"^model name\s*:\s*(.+)$", text, re.MULTILINE)
                info["cpu_model"] = match.group(1).strip() if match else None
                pairs = set()
                physical_id, core_id = None, None
                for line in text.splitlines() + [""]:
                    if line.startswith("physical id"):
                        physical_id = line.split(":", 1)[1].strip()
                    elif line.startswith("core id"):
                        core_id = line.split(":", 1)[1].strip()
                    elif not line.strip() and core_id is not None:
                        pairs.add((physical_id, core_id))
                        physical_id = core_id = None
                info["physical_cores"] = len(pairs) or None
                info["logical_threads"] = os.cpu_count()
            except Exception:
                unavailable.append("CPU")
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            try:
                match = re.search(r"^MemTotal:\s*(\d+)\s*kB", meminfo.read_text(encoding="utf-8"), re.MULTILINE)
                info["ram_bytes"] = int(match.group(1)) * 1024 if match else None
            except Exception:
                unavailable.append("物理内存")
    return info


def _collect_nvidia_gpu():
    """nvidia-smi 轻量读取显卡名称与总显存，不导入 torch。"""
    try:
        completed = _run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            NVIDIA_SMI_TIMEOUT,
        )
        line = next((item for item in (completed.stdout or "").splitlines() if item.strip()), "")
        if not line:
            return None
        name, _, memory = line.rpartition(",")
        memory_mib = float(memory.strip())
        if not name.strip() or memory_mib <= 0:
            return None
        return {"name": name.strip(), "total_memory_bytes": int(memory_mib * 1024 * 1024), "source": "nvidia-smi"}
    except Exception:
        return None


def _collect(runtime):
    unavailable = []
    system = platform.system()
    raw = _collect_windows() if system == "Windows" else _collect_posix(unavailable)
    source = "cim" if raw else ("platform" if system != "Windows" else "unavailable")
    raw = raw or {}
    if system == "Windows" and raw:
        raw.setdefault("os_arch", platform.machine() or None)

    def pick(key):
        value = raw.get(key)
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return value.strip() if isinstance(value, str) else value

    cpu_model = pick("cpu_model")
    physical = pick("physical_cores")
    logical = pick("logical_threads") or os.cpu_count()
    ram_bytes = pick("ram_bytes")
    os_name = pick("os_name")
    if isinstance(os_name, str):
        os_name = re.sub(r"^Microsoft\s+", "", os_name).strip() or None
    os_version = pick("os_version")
    os_arch = pick("os_arch") or platform.machine() or None
    manufacturer = pick("manufacturer")
    model = pick("model")

    if not (manufacturer or model):
        unavailable.append("制造商/型号")
    if not cpu_model:
        unavailable.append("CPU 型号")
    if not ram_bytes:
        unavailable.append("物理内存")
    if not os_name:
        unavailable.append("操作系统")

    gpu = _collect_nvidia_gpu()
    if gpu is None:
        unavailable.append("GPU")

    runtime = runtime or {}
    return {
        "source": source,
        "machine": {"manufacturer": manufacturer, "model": model},
        "cpu": {"model": cpu_model, "physical_cores": physical, "logical_threads": logical},
        "memory": {"total_bytes": ram_bytes, "display": format_bytes(ram_bytes)},
        "os": {"name": os_name, "version": os_version, "architecture": os_arch},
        "gpu": {
            "name": gpu["name"] if gpu else None,
            "total_memory_bytes": gpu["total_memory_bytes"] if gpu else None,
            "display": format_bytes(gpu["total_memory_bytes"]) if gpu else None,
            "source": gpu["source"] if gpu else None,
        },
        "runtime": {
            "torch": runtime.get("torch_version"),
            "torchvision": runtime.get("torchvision_version"),
            "cuda": runtime.get("cuda_version"),
            "cuda_available": bool(runtime.get("cuda_available")),
        },
        "unavailable": sorted({item for item in unavailable if item}),
        "privacy": "不采集序列号、用户名与主机名",
    }


def collect_device_info(runtime=None, force=False):
    """30 秒内复用缓存；force 刷新在锁内串行，避免并发重复采集。"""
    now = time.time()
    with _lock:
        if not force and _cache["data"] is not None and now - _cache["at"] < CACHE_TTL_SECONDS:
            data = dict(_cache["data"])
            data["cached"] = True
            data["cache_age_seconds"] = round(now - _cache["at"], 1)
            return data
        data = _collect(runtime)
        data["detected_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        data["cached"] = False
        data["cache_ttl_seconds"] = CACHE_TTL_SECONDS
        _cache["at"] = now
        _cache["data"] = data
        result = dict(data)
        result["cache_age_seconds"] = 0.0
        return result


def clear_cache():
    with _lock:
        _cache["at"] = 0.0
        _cache["data"] = None
