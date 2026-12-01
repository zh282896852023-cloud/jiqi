"use strict";

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const numberFormat = new Intl.NumberFormat("zh-CN");
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
const viewNames = {
  home: "首页", overview: "数据集", architecture: "模型配置", training: "实验室",
  models: "模型管理", evaluation: "测试评估", predict: "图片预测", about: "关于",
};
const appViews = new Set(["overview", "architecture", "training", "models", "evaluation", "predict"]);
const classInfo = [
  ["未标注", "#000000"], ["建筑", "#464646"], ["栅栏", "#be9999"], ["其他", "#faaaa0"],
  ["行人", "#dc143c"], ["杆", "#999999"], ["道路标线", "#9dea32"], ["道路", "#804080"],
  ["人行道", "#f423e8"], ["植被", "#6b8e23"], ["车辆", "#00008e"], ["墙", "#66669c"], ["交通标志", "#dcdc00"],
];
const state = {
  overview: null,
  architectures: [],
  models: [],
  tasks: [],
  trainId: localStorage.getItem("jiqi.trainId") || null,
  evaluationId: null,
  resumeSourceId: localStorage.getItem("jiqi.resumeSource") || null,
  predictTaskId: localStorage.getItem("jiqi.predictTaskId") || null,
  checkpointSeen: new Set(),
  checkpointJobs: new Set(),
  statuses: {},
  statusesReady: false,
  polling: false,
  pollErrors: 0,
  architecture: localStorage.getItem("jiqi.architecture") || null,
  predictFile: null,
  predictResult: null,
  augmentation: null,
  augmentationDirty: false,
  viewerMode: "overlay",
};

const ARCH_LABELS = { unet: "U-Net", deeplabv3plus: "DeepLabV3+", fcn: "FCN" };

async function api(path, options = {}) {
  const response = await fetch(path, { headers: { "Content-Type": "application/json", ...(options.headers || {}) }, ...options });
  let data;
  try { data = await response.json(); } catch { throw new Error(`服务返回了非 JSON 响应（HTTP ${response.status}）`); }
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>'"]/g, char => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;" })[char]);
}

function formatNumber(value, digits = 6) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "—";
}

function formatPercent(value, digits = 2) {
  return typeof value === "number" && Number.isFinite(value) ? `${(value * 100).toFixed(digits)}%` : "—";
}

function formatDate(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString("zh-CN", { hour12: false, month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" });
}

function logTime(value) {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "--:--:--" : date.toLocaleTimeString("zh-CN", { hour12: false });
}

function paramText(value) {
  if (!Number.isFinite(value)) return "—";
  if (value >= 1e6) return `${(value / 1e6).toFixed(2)} M`;
  return numberFormat.format(value);
}

function toast(message, type = "info") {
  const item = document.createElement("div");
  item.className = `toast ${type}`;
  item.textContent = message;
  $("#toast-region").append(item);
  setTimeout(() => item.remove(), 5000);
}

function animateNumber(element, value, formatter = numberFormat.format) {
  if (!element) return;
  const target = Number(value);
  if (!Number.isFinite(target)) { element.textContent = "—"; return; }
  if (reducedMotion.matches) { element.textContent = formatter(target); return; }
  const start = Number(element.dataset.value || 0);
  const duration = 520;
  const began = performance.now();
  element.dataset.value = String(target);
  const tick = now => {
    const progress = Math.min(1, (now - began) / duration);
    const eased = 1 - Math.pow(1 - progress, 3);
    element.textContent = formatter(start + (target - start) * eased);
    if (progress < 1) requestAnimationFrame(tick);
    else element.textContent = formatter(target);
  };
  requestAnimationFrame(tick);
}

function statusBadge(status) {
  const map = {
    running: ["info", "运行中"], completed: ["success", "已完成"], failed: ["danger", "失败"],
    paused: ["warning", "已暂停"], interrupted: ["warning", "已中断"], queued: ["neutral", "排队中"],
  };
  const [kind, text] = map[status] || ["neutral", status || "等待任务"];
  return `<span class="badge ${kind}">${escapeHtml(text)}</span>`;
}

function switchView(name) {
  if (!viewNames[name]) return;
  $$(".view").forEach(view => {
    const active = view.id === `view-${name}`;
    view.classList.toggle("active", active);
    if (active) {
      view.classList.remove("view-enter");
      void view.offsetWidth;
      view.classList.add("view-enter");
    }
  });
  $$(".site-nav-item").forEach(item => {
    const active = item.dataset.view === name;
    item.classList.toggle("active", active);
    if (active) item.setAttribute("aria-current", "page");
    else item.removeAttribute("aria-current");
  });
  const isApp = appViews.has(name);
  document.body.classList.toggle("app-mode", isApp);
  document.body.classList.toggle("home-mode", !isApp);
  $("#breadcrumb-current").textContent = viewNames[name];
  closeNav();
  history.replaceState(null, "", `#${name}`);
  if (name === "models") loadModels();
  if (name === "predict") loadPredictions();
  if (window.JiqiGlobe) window.JiqiGlobe.setActive(name === "home");
  window.scrollTo({ top: 0, behavior: reducedMotion.matches ? "auto" : "smooth" });
}

function closeNav() {
  $("#site-nav").classList.remove("open");
  $("#nav-toggle").setAttribute("aria-expanded", "false");
}

function renderPalette() {
  $("#class-palette").innerHTML = classInfo.map(([name, color], index) =>
    `<div class="class-chip"><i style="background:${color}"></i><b>${String(index).padStart(2, "0")}</b><span>${name}</span></div>`
  ).join("");
  const legend = classInfo.map(([name, color], index) =>
    `<span class="legend-item"><i style="background:${color}"></i>${String(index).padStart(2, "0")} ${name}</span>`
  ).join("");
  const target = $("#predict-legend");
  if (target) target.innerHTML = legend;
}

/* ---------------- 概览 ---------------- */
async function loadOverview(showMessage = false) {
  try {
    const data = await api("/api/overview");
    state.overview = data;
    renderOverview(data);
    renderAugmentation(data.augmentation);
    if (showMessage) toast("已重新读取数据与环境状态");
  } catch (error) {
    if (showMessage) toast(error.message, "error");
  }
}

function renderOverview(data) {
  const { counts, total, missing_pairs: missing, sha256 } = data.dataset;
  animateNumber($("#train-count"), counts.train);
  animateNumber($("#val-count"), counts.val);
  animateNumber($("#test-count"), counts.test);
  animateNumber($("#total-count"), total);
  ["train", "val", "test"].forEach(split => { $(`#split-${split}`).style.width = `${(counts[split] / total) * 100}%`; });
  const integrity = $("#integrity-badge");
  integrity.textContent = missing === 0 ? "文件完整" : `${missing} 对文件缺失`;
  integrity.className = `badge ${missing === 0 ? "success" : "danger"}`;
  $("#split-sha").textContent = sha256 ? `${sha256.slice(0, 24)}…` : "—";
  $("#split-sha").title = sha256 || "";
  const runtime = data.runtime;
  $("#torch-version").textContent = runtime.torch_version || "读取失败";
  $("#torchvision-version").textContent = runtime.torchvision_version || "—";
  $("#cuda-version").textContent = runtime.cuda_version || "—";
  const checkpoint = runtime.checkpoint;
  $("#original-checkpoint").textContent = checkpoint
    ? `第 ${checkpoint.epoch ?? "?"} 轮 · ${formatNumber(checkpoint.val_loss, 6)}`
    : (data.original_model_available ? "文件可用" : "不可用");
  renderSplit(data.split || {});
  const totalCount = data.split?.total || total;
  $("#split-total").textContent = numberFormat.format(totalCount);
  updateExpectedCounts();
  const homeTotal = $("#home-total");
  if (homeTotal) {
    const classes = data.num_classes ?? "—";
    const resolution = Array.isArray(data.image_size) ? `${data.image_size[0]} × ${data.image_size[1]}` : "—";
    homeTotal.textContent = numberFormat.format(total);
    $("#home-classes").textContent = classes;
    $("#home-resolution").textContent = resolution;
    $("#about-total").textContent = numberFormat.format(total);
    $("#about-classes").textContent = classes;
    $("#about-resolution").textContent = resolution;
  }
}

/* ---------------- 计算设备 ---------------- */
const CLIENT_MISSING = "浏览器未提供";

function browserOsName() {
  const ua = navigator.userAgent;
  if (/Windows NT 10/i.test(ua)) return "Windows 10/11";
  if (/Windows NT 6\.3/i.test(ua)) return "Windows 8.1";
  if (/Windows/i.test(ua)) return "Windows";
  if (/Android/i.test(ua)) return "Android";
  if (/iPhone|iPad|iPod/i.test(ua)) return "iOS";
  if (/Mac OS X/i.test(ua)) return "macOS";
  if (/Linux/i.test(ua)) return "Linux";
  return null;
}

function browserName() {
  const brands = navigator.userAgentData?.brands || [];
  const known = brands.find(item => !/Not.?A.?Brand|Chromium/i.test(item.brand));
  if (known) {
    const match = navigator.userAgent.match(new RegExp(known.brand.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + "/(\\d+)"));
    return match ? `${known.brand} ${match[1]}` : known.brand;
  }
  const ua = navigator.userAgent;
  const patterns = [[/Edg\/(\d+)/, "Edge"], [/Firefox\/(\d+)/, "Firefox"], [/Chrome\/(\d+)/, "Chrome"], [/Version\/(\d+).*Safari/, "Safari"]];
  for (const [pattern, label] of patterns) {
    const match = ua.match(pattern);
    if (match) return `${label} ${match[1]}`;
  }
  return null;
}

function webglRendererName() {
  try {
    const canvas = document.createElement("canvas");
    const gl = canvas.getContext("webgl") || canvas.getContext("experimental-webgl");
    if (!gl) return null;
    const extension = gl.getExtension("WEBGL_debug_renderer_info");
    const value = extension ? gl.getParameter(extension.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
    return value ? String(value) : null;
  } catch {
    return null;
  }
}

async function webgpuAdapterName() {
  try {
    if (!navigator.gpu || typeof navigator.gpu.requestAdapter !== "function") return null;
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return null;
    const info = adapter.info || {};
    return [info.vendor, info.architecture, info.description || adapter.name].filter(Boolean).join(" · ") || "可用";
  } catch {
    return null;
  }
}

async function detectClientDevice() {
  const browser = browserName();
  const system = browserOsName();
  const label = [browser, system].filter(Boolean).join(" · ") || CLIENT_MISSING;
  const threads = Number.isFinite(navigator.hardwareConcurrency) ? navigator.hardwareConcurrency : null;
  const memory = Number.isFinite(navigator.deviceMemory) ? navigator.deviceMemory : null;
  const renderer = webglRendererName();

  $("#client-device-name").textContent = label;
  $("#client-device-name").title = label;
  $("#client-device-note").textContent = `逻辑线程 ${threads ?? "未提供"} · 内存约 ${memory ? `${memory} GB` : "未提供"}`;
  $("#client-platform").textContent = label;
  $("#client-threads").textContent = threads ? `${threads} 个` : CLIENT_MISSING;
  $("#client-memory").textContent = memory ? `约 ${memory} GB` : `${CLIENT_MISSING}（隐私限制）`;
  $("#client-webgl").textContent = renderer || `${CLIENT_MISSING}（可能被屏蔽）`;
  $("#client-webgl").title = renderer || "";
  $("#client-detected").textContent = `检测于 ${new Date().toLocaleTimeString("zh-CN", { hour12: false })}`;
  $("#client-webgpu").textContent = "检测中…";
  const gpu = await webgpuAdapterName();
  $("#client-webgpu").textContent = gpu || CLIENT_MISSING;
  $("#client-webgpu").title = gpu || "";
}

function renderBackendDevice(data) {
  const missing = "未提供";
  const machine = [data.machine?.manufacturer, data.machine?.model].filter(Boolean).join(" ");
  const cores = [
    data.cpu?.physical_cores ? `${data.cpu.physical_cores} 物理核心` : null,
    data.cpu?.logical_threads ? `${data.cpu.logical_threads} 逻辑线程` : null,
  ].filter(Boolean).join(" / ");
  const osLabel = [data.os?.name, data.os?.architecture].filter(Boolean).join(" · ");
  const gpuLabel = data.gpu?.name
    ? `${data.gpu.name}${data.gpu.display ? ` · ${data.gpu.display}` : ""}`
    : missing;
  const runtime = data.runtime || {};
  const runtimeLabel = `CUDA ${runtime.cuda || missing} · PyTorch ${runtime.torch || missing}${runtime.cuda_available ? "" : "（CPU）"}`;
  const values = {
    "#backend-machine": machine || missing,
    "#backend-cpu": data.cpu?.model || missing,
    "#backend-cores": cores || missing,
    "#backend-memory": data.memory?.display || missing,
    "#backend-os": osLabel || missing,
    "#backend-gpu": gpuLabel,
    "#backend-runtime": runtimeLabel,
  };
  Object.entries(values).forEach(([selector, text]) => {
    const node = $(selector);
    if (!node) return;
    node.textContent = text;
    node.title = text;
  });
  $("#backend-detected").textContent = data.detected_at ? `检测于 ${formatDate(data.detected_at)}` : "—";
}

async function loadDevice(force = false) {
  const button = $("#device-refresh-backend");
  if (button) button.disabled = true;
  try {
    const data = await api(`/api/device${force ? "?force=1" : ""}`);
    renderBackendDevice(data);
    if (force) toast("已重新检测训练计算设备");
  } catch (error) {
    $("#backend-detected").textContent = "读取失败";
    if (force) toast(error.message, "error");
  } finally {
    if (button) button.disabled = false;
  }
}

function renderAugmentation(data) {
  if (!data) return;
  state.augmentation = data;
  $("#aug-summary").textContent = data.summary;
  $("#aug-updated").textContent = data.updated_at ? formatDate(data.updated_at) : "默认配置 · 尚未保存";
  $("#aug-scope").textContent = data.scope;
  $("#aug-state").textContent = data.enabled ? "已应用" : "全部关闭";
  $("#aug-state").className = `badge ${data.enabled ? "info" : "neutral"}`;
  $("#aug-dirty").hidden = !state.augmentationDirty;
  if (!state.augmentationDirty) {
    const config = data.config;
    $("#aug-flip").checked = config.horizontal_flip;
    $("#aug-crop").checked = config.random_crop;
    $("#aug-color").checked = config.color_jitter;
    $("#aug-erase").checked = config.random_erasing;
    $("#aug-rotation").value = config.rotation_degrees;
    $("#aug-rotation-number").value = config.rotation_degrees;
    $("#aug-rotation-value").textContent = `${config.rotation_degrees}°`;
  }
}

function markAugmentationDirty() {
  state.augmentationDirty = true;
  $("#aug-dirty").hidden = false;
  $("#aug-success").textContent = "";
  $("#aug-error").textContent = "";
}

function setAugRotation(rawValue) {
  const parsed = Number(rawValue);
  const value = Number.isFinite(parsed) ? Math.max(0, Math.min(30, Math.trunc(parsed))) : 0;
  $("#aug-rotation").value = value;
  $("#aug-rotation-number").value = value;
  $("#aug-rotation-value").textContent = `${value}°`;
  markAugmentationDirty();
}

function augmentationPayload() {
  const current = state.augmentation?.config || {};
  return {
    horizontal_flip: $("#aug-flip").checked,
    random_crop: $("#aug-crop").checked,
    color_jitter: $("#aug-color").checked,
    random_erasing: $("#aug-erase").checked,
    rotation_degrees: Number($("#aug-rotation-number").value),
    flip_prob: current.flip_prob ?? 0.5,
    crop_scale_min: current.crop_scale_min ?? 0.6,
    color_strength: current.color_strength ?? 0.2,
    erase_prob: current.erase_prob ?? 0.25,
  };
}

async function saveAugmentation() {
  const button = $("#aug-save");
  button.disabled = true;
  $("#aug-error").textContent = "";
  $("#aug-success").textContent = "";
  try {
    const data = await api("/api/augmentation", { method: "POST", body: JSON.stringify(augmentationPayload()) });
    state.augmentationDirty = false;
    renderAugmentation(data);
    $("#aug-success").textContent = `保存成功：${data.summary}`;
    toast("数据增强配置已保存，新训练将使用此快照");
  } catch (error) {
    $("#aug-error").textContent = `保存失败：${error.message}`;
    toast(error.message, "error");
  } finally {
    button.disabled = false;
  }
}

function renderSplit(split) {
  const counts = split.counts || { train: 0, val: 0, test: 0 };
  $("#split-now-train").textContent = numberFormat.format(counts.train || 0);
  $("#split-now-val").textContent = numberFormat.format(counts.val || 0);
  $("#split-now-test").textContent = numberFormat.format(counts.test || 0);
  $("#split-updated").textContent = formatDate(split.updated_at);
  const meta = split.meta;
  $("#split-source").textContent = meta ? "自定义划分" : "原始划分";
  $("#split-config").textContent = meta
    ? `${meta.ratios.train}/${meta.ratios.val}/${meta.ratios.test} · seed ${meta.seed}`
    : "原始 dataA–E 分组";
  $("#split-backup").textContent = meta?.backup || "执行划分后生成";
  $("#split-backup").title = meta?.backup || "";
  if (meta) {
    ["train", "val", "test"].forEach(key => {
      $(`#ratio-${key}`).value = meta.ratios[key];
      $(`#ratio-${key}-range`).value = meta.ratios[key];
    });
    $("#split-seed").value = meta.seed;
  }
  updateRatioSum();
}

/* ---------------- 划分 ---------------- */
function splitRatios() {
  return Object.fromEntries(["train", "val", "test"].map(key => {
    const value = Number($(`#ratio-${key}`).value);
    return [key, Number.isFinite(value) ? Math.trunc(value) : 0];
  }));
}

function ratioLimit(key, ratios = splitRatios()) {
  const others = ["train", "val", "test"].filter(item => item !== key).reduce((sum, item) => sum + Math.max(0, ratios[item]), 0);
  return Math.max(1, Math.min(98, 100 - others));
}

function setRatioValue(key, rawValue) {
  const text = String(rawValue ?? "").trim();
  if (!text) { updateRatioSum(); return; }
  const requested = Number(text);
  if (!Number.isFinite(requested)) { updateRatioSum(); return; }
  const maximum = ratioLimit(key);
  const value = Math.min(maximum, Math.max(1, Math.trunc(requested)));
  $(`#ratio-${key}`).value = value;
  $(`#ratio-${key}-range`).value = value;
  const note = $("#ratio-limit-note");
  note.dataset.clamped = requested > maximum ? "1" : "";
  if (requested > maximum) {
    note.textContent = `该项当前最多 ${maximum}%，已自动限幅；请先降低其他项释放额度。`;
  }
  updateRatioSum();
}

function expectedCounts(total, ratios) {
  const raw = { train: total * ratios.train / 100, val: total * ratios.val / 100, test: total * ratios.test / 100 };
  const counts = { train: Math.floor(raw.train), val: Math.floor(raw.val), test: Math.floor(raw.test) };
  let remainder = total - counts.train - counts.val - counts.test;
  const order = ["train", "val", "test"].sort((a, b) => (raw[b] - counts[b]) - (raw[a] - counts[a]));
  for (let index = 0; index < remainder; index += 1) counts[order[index % 3]] += 1;
  return counts;
}

function updateRatioSum() {
  const ratios = splitRatios();
  const sum = ratios.train + ratios.val + ratios.test;
  const node = $("#ratio-sum");
  node.textContent = `${sum}%`;
  node.className = sum === 100 ? "" : "invalid";
  ["train", "val", "test"].forEach(key => {
    const maximum = ratioLimit(key, ratios);
    $(`#ratio-${key}`).max = maximum;
    $(`#ratio-${key}-range`).max = maximum;
  });
  $("#split-execute").disabled = sum !== 100;
  const note = $("#ratio-limit-note");
  if (note && note.dataset.clamped !== "1") {
    note.textContent = sum === 100
      ? "合计已达 100%：各项不能继续增加；降低一项后，其余项会自动获得可增加空间。"
      : `当前合计 ${sum}%，还可分配 ${Math.max(0, 100 - sum)}%；合计必须为 100% 才能执行。`;
  }
  updateExpectedCounts();
}

function updateExpectedCounts() {
  const total = state.overview?.split?.total || state.overview?.dataset?.total || 5000;
  const counts = expectedCounts(total, splitRatios());
  ["train", "val", "test"].forEach(key => { $(`#ratio-${key}-count`).textContent = `≈ ${numberFormat.format(counts[key])}`; });
}

async function executeSplit() {
  const ratios = splitRatios();
  const button = $("#split-execute");
  const errorBox = $("#split-error");
  errorBox.textContent = "";
  if (ratios.train + ratios.val + ratios.test !== 100) { errorBox.textContent = "三项比例合计必须为 100%"; return; }
  if (!window.confirm(`将按 ${ratios.train}/${ratios.val}/${ratios.test} 重新划分并用新文件替换 datasets/split.csv，原文件会先备份。继续？`)) return;
  button.disabled = true;
  try {
    const result = await api("/api/split/execute", {
      method: "POST",
      body: JSON.stringify({ ...ratios, seed: Number($("#split-seed").value) }),
    });
    renderSplit(result.split);
    await loadOverview();
    toast(`划分完成：${result.counts.train}/${result.counts.val}/${result.counts.test}`);
  } catch (error) {
    errorBox.textContent = error.message;
  } finally {
    button.disabled = false;
  }
}

/* ---------------- 架构 ---------------- */
async function loadArchitectures() {
  const grid = $("#arch-grid");
  $("#arch-use").disabled = true;
  grid.innerHTML = '<div class="card empty-state" role="status">正在读取架构信息……</div>';
  try {
    const data = await api("/api/architectures");
    if (!Array.isArray(data.architectures) || !data.architectures.length) {
      throw new Error("后端未返回模型架构，请确认新版服务已启动");
    }
    state.architectures = data.architectures;
    renderArchitectures();
    $("#arch-use").disabled = false;
  } catch (error) {
    state.architectures = [];
    $("#architecture-selected").textContent = "读取失败";
    grid.innerHTML = `<div class="card empty-state" role="alert"><h3>模型配置读取失败</h3><p>${escapeHtml(error.message)}</p><p>请确认当前端口运行的是新版后端，且模型依赖已安装。</p><button type="button" class="button secondary" data-retry-architectures>重新读取 / 重试</button></div>`;
  }
}

function selectedArchitecture() {
  return state.architecture || state.architectures.find(item => item.default)?.id || "unet";
}

function renderArchitectures() {
  const grid = $("#arch-grid");
  if (!state.architectures.length) { grid.innerHTML = '<div class="card empty-state">架构信息不可用</div>'; return; }
  if (!state.architectures.some(item => item.id === state.architecture)) {
    state.architecture = state.architectures.find(item => item.default)?.id || state.architectures[0].id;
  }
  grid.innerHTML = state.architectures.map(item => `
    <button class="arch-card card ${item.id === selectedArchitecture() ? "selected" : ""}" data-arch="${item.id}">
      <div class="arch-card-head"><span class="arch-name">${escapeHtml(item.name)}</span><span class="badge ${item.id === selectedArchitecture() ? "info" : "neutral"}">${item.id === selectedArchitecture() ? "已选" : item.short}</span></div>
      <p>${escapeHtml(item.description)}</p>
      <div class="arch-metrics"><span><b>${paramText(item.params)}</b>参数</span><span><b>${item.num_classes}</b>类别</span></div>
      <span class="arch-select">${item.id === selectedArchitecture() ? "当前选择" : "选择此架构"}</span>
    </button>
  `).join("");
  renderArchDetail();
  $("#train-arch-badge").textContent = ARCH_LABELS[selectedArchitecture()];
  $("#summary-arch").textContent = ARCH_LABELS[selectedArchitecture()];
}

function renderArchDetail() {
  const item = state.architectures.find(entry => entry.id === selectedArchitecture());
  if (!item) return;
  $("#architecture-selected").textContent = `已选：${item.name}`;
  $("#arch-detail-title").textContent = `${item.name} · ${paramText(item.params)} 参数`;
  $("#arch-detail-badge").textContent = item.short;
  $("#arch-detail-desc").textContent = item.description;
  $("#arch-summary").innerHTML = item.summary.map(line => `<li>${escapeHtml(line)}</li>`).join("");
  $("#arch-source").textContent = item.weights;
}

function selectArchitecture(id, announce = true) {
  if (!state.architectures.some(item => item.id === id)) return;
  state.architecture = id;
  localStorage.setItem("jiqi.architecture", id);
  renderArchitectures();
  if (announce) toast(`新训练将使用 ${ARCH_LABELS[id]}`);
}

/* ---------------- 模型 ---------------- */
async function loadModels() {
  try {
    const data = await api("/api/models");
    state.models = data.models;
    renderModels(data.models);
    renderModelOptions(data.models);
  } catch (error) {
    $("#models-body").innerHTML = `<tr><td colspan="7" class="table-loading">${escapeHtml(error.message)}</td></tr>`;
  }
}

function renderModels(models) {
  if (!models.length) {
    $("#models-body").innerHTML = '<tr><td colspan="7" class="table-loading">暂无可用权重</td></tr>';
    return;
  }
  $("#models-body").innerHTML = models.map(model => {
    const typeBadge = model.quick
      ? '<span class="badge warning">快速验证产物</span>'
      : (model.id === "original" ? '<span class="badge info">既有权重</span>' : '<span class="badge success">训练产物</span>');
    const download = model.available
      ? `<a class="download-link" href="/api/models/${encodeURIComponent(model.id)}/download"><svg><use href="#i-download"/></svg>下载 .pth</a>`
      : '<span class="muted">文件不可用</span>';
    const arch = `<span class="badge ${model.architecture === "deeplabv3plus" ? "violet" : model.architecture === "fcn" ? "cyan" : "info"}">${escapeHtml(model.architecture_name || ARCH_LABELS[model.architecture] || "U-Net")}</span>`;
    return `<tr>
      <td><div class="model-name"><strong>${escapeHtml(model.name)}</strong><span>${escapeHtml(model.id)} · ${escapeHtml(formatDate(model.created_at))}</span></div></td>
      <td>${arch}</td>
      <td><div class="model-scope">${typeBadge}<small>${escapeHtml(model.scope_label || model.source || "—")}</small></div></td>
      <td class="number-cell">${model.best_epoch ?? "—"}</td>
      <td class="number-cell">${formatNumber(model.val_loss, 6)}</td>
      <td class="number-cell">${model.size_bytes ? `${(model.size_bytes / 1024 / 1024).toFixed(2)} MB` : "—"}</td>
      <td>${download}</td>
    </tr>`;
  }).join("");
}

function renderModelOptions(models) {
  [["#evaluate-model", ""], ["#predict-model", ""]].forEach(([selector]) => {
    const select = $(selector);
    if (!select) return;
    const previous = select.value || "original";
    select.replaceChildren();
    models.filter(model => model.available).forEach(model => {
      const option = document.createElement("option");
      option.value = model.id;
      option.textContent = `${model.name} · ${model.architecture_name || ARCH_LABELS[model.architecture] || "U-Net"}`;
      select.append(option);
    });
    if (!select.options.length) {
      const option = document.createElement("option");
      option.value = "";
      option.textContent = "暂无可用权重";
      select.append(option);
    } else if ([...select.options].some(option => option.value === previous)) {
      select.value = previous;
    }
  });
}

/* ---------------- 训练 ---------------- */
function renderGlobal(active, external) {
  const status = $("#global-status");
  if (active) {
    status.innerHTML = `<span class="status-dot running"></span><span>${escapeHtml(active.id)} · ${escapeHtml(active.stage)}</span>`;
  } else if (external) {
    status.innerHTML = `<span class="status-dot running"></span><span>${escapeHtml(external)}</span>`;
  } else {
    status.innerHTML = '<span class="status-dot idle"></span><span>无运行任务</span>';
  }
  const busy = Boolean(active || external);
  $("#train-submit").disabled = busy;
  $("#evaluate-submit").disabled = busy;
  $("#predict-submit").disabled = busy;
  const resumeButton = $("#resume-submit");
  if (resumeButton) resumeButton.disabled = busy;
  $("#train-continue").disabled = busy;
}

function resumableTrainTasks() {
  return state.tasks.filter(task => task.kind === "train" && ["paused", "completed", "failed", "interrupted"].includes(task.status));
}

function renderResumeSources(selectedId) {
  const select = $("#resume-source-task");
  const candidates = resumableTrainTasks();
  select.innerHTML = candidates.map(task => `<option value="${escapeHtml(task.id)}">${escapeHtml(task.id)} · ${escapeHtml(ARCH_LABELS[task.config?.architecture] || "U-Net")} · ${escapeHtml(task.status)}</option>`).join("");
  if (candidates.some(task => task.id === selectedId)) select.value = selectedId;
}

async function loadResumeCheckpoints(taskId) {
  const select = $("#resume-checkpoint");
  select.disabled = true;
  try {
    const data = await api(`/api/tasks/${encodeURIComponent(taskId)}/checkpoints`);
    if (state.trainId !== taskId) return;
    select.innerHTML = '<option value="">自动选择（last 优先）</option>' + data.checkpoints.map(item => {
      const epoch = item.epoch ?? "—";
      return `<option value="${escapeHtml(item.name)}">${item.kind === "last" ? "最近保存" : item.kind === "best" ? "最佳权重" : "定期保存"} · 第 ${epoch} 轮 · ${escapeHtml(item.name)}</option>`;
    }).join("");
  } catch (error) {
    select.innerHTML = `<option value="">读取失败：${escapeHtml(error.message)}</option>`;
  } finally {
    select.disabled = false;
  }
}

function chooseResumeSource(taskId) {
  const job = state.tasks.find(task => task.id === taskId && task.kind === "train");
  if (!job) return;
  state.trainId = taskId;
  state.resumeSourceId = taskId;
  localStorage.setItem("jiqi.trainId", taskId);
  localStorage.setItem("jiqi.resumeSource", taskId);
  renderTraining(job);
  switchView("training");
}

function openResumeHistory() {
  const candidates = resumableTrainTasks();
  if (!candidates.length) { toast("暂无可续训的历史任务或 checkpoint", "error"); return; }
  const preferred = candidates.find(task => task.id === state.resumeSourceId) || candidates[0];
  chooseResumeSource(preferred.id);
  $("#resume-panel").hidden = false;
  $("#resume-source-task").focus();
}

function renderTraining(job) {
  $("#train-empty").hidden = Boolean(job);
  $("#train-process").hidden = !job;
  const status = $("#train-status");
  status.outerHTML = statusBadge(job?.status).replace('class="badge ', 'id="train-status" class="badge ');
  const resumePanel = $("#resume-panel");
  if (!job) {
    $("#train-logs").innerHTML = '<div class="terminal-placeholder">等待真实任务输出……</div>';
    resumePanel.hidden = true;
    $("#train-continue").hidden = true;
    $("#checkpoint-saves").hidden = true;
    return;
  }
  state.trainId = job.id;
  localStorage.setItem("jiqi.trainId", job.id);
  const config = job.config || {};
  $("#train-task-id").textContent = job.id;
  $("#train-device").textContent = `${(config.architecture || "unet").toUpperCase()} · ${String(config.device || "auto").toUpperCase()} · batch ${config.batch_size} · lr ${config.learning_rate}`;
  $("#train-stage").textContent = job.stage || "—";
  const target = job.epochs || config.target_epochs || config.epochs;
  $("#train-batch").textContent = job.batch ? `批次 ${job.batch} / ${job.batches}` : `轮次 ${job.epoch || 0} / ${target}`;
  const progress = Math.max(0, Math.min(100, Number(job.progress) || 0));
  $("#train-progress").style.width = `${progress}%`;
  $("#train-progress-text").textContent = `${progress.toFixed(1)}%`;
  const scope = job.result?.scope_label || (config.quick
    ? `快速验证：train 前 ${config.train_limit}，val 前 ${config.val_limit}`
    : "完整 train / val 数据集");
  const resumeInfo = config.resume ? ` · 续训自 ${config.resume.source_task_id}（已完成 ${config.resume.completed_epoch} 轮）` : "";
  $("#train-scope").textContent = `${scope}${resumeInfo}`;
  renderLossChart(job.history || []);
  $("#epoch-strip").innerHTML = (job.history || []).slice(-24).map(item =>
    `<div class="epoch-chip"><b>EP ${item.epoch}</b><span>${formatNumber(item.val_loss, 4)}</span><em>${typeof item.lr === "number" ? item.lr.toExponential(1) : ""}</em></div>`
  ).join("");
  renderLogs($("#train-logs"), job.logs || []);
  renderCheckpointSaves(job);
  const result = $("#train-result");
  if (job.status === "paused") {
    result.hidden = false;
    result.className = "result-banner warning";
    result.innerHTML = `<strong>已在第 ${job.result?.completed_epoch ?? job.epoch} 轮安全暂停</strong><br>last checkpoint 已落盘；可在下方修改参数后继续训练。`;
  } else if (job.result && job.status === "completed") {
    result.hidden = false;
    result.className = `result-banner ${job.result.quick ? "warning" : ""}`;
    const reason = job.result.stopped_reason === "early_stopping" ? " · 早停触发" : "";
    result.innerHTML = `<strong>${job.result.quick ? "快速验证产物已保存（非正式模型）" : "训练完成"}</strong><br>完成 ${job.result.completed_epoch} 轮 · 最佳第 ${job.result.best_epoch} 轮 · val loss ${formatNumber(job.result.best_val_loss, 6)}${reason}`;
  } else {
    result.hidden = true;
  }
  const pauseButton = $("#train-pause");
  const isActive = job.status === "running";
  pauseButton.disabled = !isActive || job.pause_requested;
  pauseButton.innerHTML = job.pause_requested
    ? '<svg><use href="#i-pause"/></svg>已请求暂停'
    : '<svg><use href="#i-pause"/></svg>暂停并保存';
  $("#pause-note").textContent = isActive
    ? (job.pause_requested ? "将在本轮结束保存 last checkpoint 并确认 paused。" : "暂停请求在本轮结束的安全边界生效。")
    : "只有运行中的训练任务可暂停。";
  const canResume = ["paused", "completed", "failed", "interrupted"].includes(job.status);
  resumePanel.hidden = !canResume;
  $("#train-continue").hidden = !canResume;
  if (canResume) {
    state.resumeSourceId = job.id;
    localStorage.setItem("jiqi.resumeSource", job.id);
    renderResumeSources(job.id);
    $("#resume-source").textContent = `来源 ${job.id} · 当前最佳 ${formatNumber(job.result?.best_val_loss, 6)}`;
    if (!resumePanel.dataset.for || resumePanel.dataset.for !== job.id) {
      resumePanel.dataset.for = job.id;
      $("#resume-epochs").value = 2;
      $("#resume-lr").value = config.learning_rate ?? 0.001;
      $("#resume-batch").value = config.batch_size ?? 2;
      $("#resume-optimizer").value = config.optimizer || "adam";
      $("#resume-wd").value = config.weight_decay ?? 0;
      $("#resume-scheduler").value = config.scheduler || "none";
      loadResumeCheckpoints(job.id);
    }
  }
  renderError($("#train-error"), job);
}

function renderLossChart(history) {
  const svg = $("#loss-chart");
  if (!svg) return;
  if (!history.length) {
    svg.innerHTML = '<text class="chart-empty" x="320" y="120" text-anchor="middle">完成第一轮后显示真实损失与学习率</text>';
    renderLrChart([]);
    return;
  }
  const width = 640, height = 250, left = 48, right = 36, top = 16, bottom = 30;
  const plotWidth = width - left - right, plotHeight = height - top - bottom;
  const maxValue = Math.max(...history.flatMap(item => [item.train_loss, item.val_loss]), 0.001) * 1.12;
  const x = index => left + (history.length === 1 ? plotWidth / 2 : index / (history.length - 1) * plotWidth);
  const y = value => top + (1 - value / maxValue) * plotHeight;
  const trainPoints = history.map((item, index) => `${x(index)},${y(item.train_loss)}`).join(" ");
  const valPoints = history.map((item, index) => `${x(index)},${y(item.val_loss)}`).join(" ");
  const grid = Array.from({ length: 5 }, (_, index) => {
    const gy = top + index / 4 * plotHeight;
    return `<line class="grid" x1="${left}" y1="${gy}" x2="${width - right}" y2="${gy}"/><text class="axis-label" x="${left - 8}" y="${gy + 3}" text-anchor="end">${(maxValue * (1 - index / 4)).toFixed(3)}</text>`;
  }).join("");
  const labels = history.map((item, index) => {
    if (history.length > 14 && index % Math.ceil(history.length / 14) !== 0 && index !== history.length - 1) return "";
    return `<text class="axis-label" x="${x(index)}" y="${height - 8}" text-anchor="middle">${item.epoch}</text>`;
  }).join("");
  const dots = history.map((item, index) =>
    `<circle class="train-point" cx="${x(index)}" cy="${y(item.train_loss)}" r="3"><title>Epoch ${item.epoch} · Train ${formatNumber(item.train_loss)}</title></circle>` +
    `<circle class="val-point" cx="${x(index)}" cy="${y(item.val_loss)}" r="3"><title>Epoch ${item.epoch} · Val ${formatNumber(item.val_loss)}</title></circle>`
  ).join("");
  svg.innerHTML = `${grid}${labels}<polyline class="train-line" points="${trainPoints}"/><polyline class="val-line" points="${valPoints}"/>${dots}`;
  renderLrChart(history);
}

function renderLrChart(history) {
  let svg = $("#lr-chart");
  if (!svg) {
    svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.id = "lr-chart";
    svg.setAttribute("class", "lr-chart");
    svg.setAttribute("viewBox", "0 0 640 70");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", "每轮学习率曲线");
    const anchor = $("#loss-chart");
    anchor.parentElement.insertBefore(svg, anchor.nextSibling);
  }
  const points = history.filter(item => typeof item.lr === "number");
  if (!points.length) { svg.innerHTML = '<text class="chart-empty" x="320" y="34" text-anchor="middle">暂无学习率记录</text>'; return; }
  const width = 640, left = 48, right = 36, top = 10, height = 62;
  const maxLr = Math.max(...points.map(item => item.lr), 1e-9);
  const minLr = Math.min(...points.map(item => item.lr), maxLr);
  const span = Math.max(maxLr - minLr, maxLr * 0.05);
  const x = index => left + (points.length === 1 ? (width - left - right) / 2 : index / (points.length - 1) * (width - left - right));
  const y = value => top + (1 - (value - minLr) / span) * (height - top - 12);
  const poly = points.map((item, index) => `${x(index)},${y(item.lr)}`).join(" ");
  svg.innerHTML = `<line class="grid" x1="${left}" y1="${height - 12}" x2="${width - right}" y2="${height - 12}"/>
    <polyline class="lr-line" points="${poly}"/>
    <text class="axis-label" x="${left - 8}" y="18" text-anchor="end">${maxLr.toExponential(2)}</text>
    <text class="axis-label" x="${left - 8}" y="${height - 10}" text-anchor="end">${minLr.toExponential(2)}</text>`;
}

function renderLogs(element, logs) {
  if (!element) return;
  const nearBottom = element.scrollHeight - element.scrollTop - element.clientHeight < 50;
  element.innerHTML = logs.length
    ? logs.map(item => `<div class="log-line ${item.level === "error" ? "error" : ""}"><time>${escapeHtml(logTime(item.time))}</time><span>${escapeHtml(item.message)}</span></div>`).join("")
    : '<div class="terminal-placeholder">等待真实任务输出……</div>';
  if (nearBottom) element.scrollTop = element.scrollHeight;
}

function renderError(element, job) {
  const hasError = Boolean(job.error || job.traceback);
  element.hidden = !hasError;
  if (hasError) $("pre", element).textContent = `${job.error || "未知错误"}\n\n${job.traceback || "无额外堆栈；请查看任务日志。"}`;
}

function updateCheckpointPlan() {
  const interval = Math.max(0, Math.min(100, Math.trunc(Number($("#checkpoint-interval").value) || 0)));
  const epochs = Math.max(1, Math.trunc(Number($('[name="epochs"]', $("#train-form")).value) || 1));
  const plan = [];
  if (interval > 0) for (let epoch = interval; epoch <= epochs; epoch += interval) plan.push(epoch);
  $("#checkpoint-plan").textContent = plan.length
    ? `保存计划：第 ${plan.slice(0, 8).join("、")}${plan.length > 8 ? "…" : ""} 轮，共 ${plan.length} 次定期 checkpoint；best / last 照常保存。`
    : "不生成定期 checkpoint；best / last 仍会保存。";
}

function renderCheckpointSaves(job) {
  const saves = job?.checkpoints || [];
  $("#checkpoint-saves").hidden = !saves.length;
  $("#checkpoint-save-list").innerHTML = saves.slice(-6).reverse().map(item =>
    `<div class="checkpoint-save-item"><span class="badge success">成功</span><b>第 ${item.epoch} 轮</b><code>${escapeHtml(item.name)}</code><small>${item.kind === "best" ? "最佳权重" : "定期保存"}</small></div>`
  ).join("");
  saves.forEach(item => {
    const key = `${job.id}:${item.kind}:${item.name}:${item.epoch}`;
    if (state.statusesReady && state.checkpointJobs.has(job.id) && !state.checkpointSeen.has(key)) {
      toast(`第 ${item.epoch} 轮保存成功：${item.name}`);
    }
    state.checkpointSeen.add(key);
  });
  state.checkpointJobs.add(job.id);
}

function renderSchedulerFields() {
  const kind = $("#scheduler").value;
  const container = $("#scheduler-fields");
  const templates = {
    none: "",
    step: `<div class="form-row two-cols"><label>step_size<input type="number" name="step_size" value="5" min="1" max="100"></label><label>gamma<input type="number" name="gamma" value="0.5" min="0.0001" max="1" step="0.05"></label></div>`,
    cosine: `<div class="form-row two-cols"><label>T_max<input type="number" name="t_max" value="10" min="1" max="200"></label><label>eta_min<input type="number" name="eta_min" value="0" min="0" max="1" step="0.00001"></label></div>`,
    plateau: `<div class="form-row two-cols"><label>factor<input type="number" name="plateau_factor" value="0.5" min="0.0001" max="1" step="0.05"></label><label>patience<input type="number" name="plateau_patience" value="2" min="1" max="50"></label></div>`,
  };
  container.innerHTML = templates[kind] || "";
}

async function submitTraining(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const button = $("#train-submit");
  const errorBox = $("#train-form-error");
  errorBox.textContent = "";
  button.disabled = true;
  try {
    const data = new FormData(form);
    const quick = $("#train-quick").checked;
    const payload = {
      architecture: selectedArchitecture(),
      epochs: Number(data.get("epochs")),
      batch_size: Number(data.get("batch_size")),
      learning_rate: Number(data.get("learning_rate")),
      device: data.get("device"),
      optimizer: data.get("optimizer"),
      momentum: Number(data.get("momentum") || 0.9),
      weight_decay: Number(data.get("weight_decay") || 0),
      scheduler: data.get("scheduler"),
      step_size: Number(data.get("step_size") || 5),
      gamma: Number(data.get("gamma") || 0.5),
      t_max: Number(data.get("t_max") || 0),
      eta_min: Number(data.get("eta_min") || 0),
      plateau_factor: Number(data.get("plateau_factor") || 0.5),
      plateau_patience: Number(data.get("plateau_patience") || 2),
      checkpoint_interval: Number(data.get("checkpoint_interval") || 0),
      grad_clip: Number(data.get("grad_clip") || 0),
      early_stopping: {
        enabled: $("#early-enabled").checked,
        patience: Number(data.get("early_patience") || 3),
        min_delta: Number(data.get("early_min_delta") || 0),
      },
      quick,
    };
    if (quick) {
      payload.train_limit = Number(data.get("train_limit"));
      payload.val_limit = Number(data.get("val_limit"));
    }
    const response = await api("/api/train", { method: "POST", body: JSON.stringify(payload) });
    state.trainId = response.task.id;
    renderTraining(response.task);
    toast(`训练任务 ${state.trainId} 已启动`);
    await loadTasks();
  } catch (error) {
    errorBox.textContent = error.message;
  } finally {
    button.disabled = false;
  }
}

async function pauseTraining() {
  if (!state.trainId) return;
  try {
    const response = await api(`/api/tasks/${encodeURIComponent(state.trainId)}/pause`, { method: "POST", body: "{}" });
    renderTraining(response.task);
    toast("暂停请求已提交，将在本轮结束时保存");
  } catch (error) {
    toast(error.message, "error");
  }
}

async function resumeTraining() {
  const sourceId = $("#resume-source-task").value || state.resumeSourceId || state.trainId;
  if (!sourceId) return;
  const errorBox = $("#resume-error");
  errorBox.textContent = "";
  const button = $("#resume-submit");
  button.disabled = true;
  $("#train-continue").disabled = true;
  try {
    const job = state.tasks.find(task => task.id === sourceId);
    const config = job?.config || {};
    const payload = {
      architecture: config.architecture,
      checkpoint: $("#resume-checkpoint").value,
      epochs: Number($("#resume-epochs").value),
      batch_size: Number($("#resume-batch").value),
      learning_rate: Number($("#resume-lr").value),
      device: config.device || "auto",
      optimizer: $("#resume-optimizer").value,
      momentum: config.momentum ?? 0.9,
      weight_decay: Number($("#resume-wd").value),
      scheduler: $("#resume-scheduler").value,
      step_size: config.step_size ?? 5,
      gamma: config.gamma ?? 0.5,
      t_max: config.t_max ?? 0,
      eta_min: config.eta_min ?? 0,
      plateau_factor: config.plateau_factor ?? 0.5,
      plateau_patience: config.plateau_patience ?? 2,
      checkpoint_interval: config.checkpoint_interval ?? 1,
      grad_clip: config.grad_clip ?? 0,
      early_stopping: config.early_stopping || { enabled: false, patience: 3, min_delta: 0 },
    };
    const response = await api(`/api/tasks/${encodeURIComponent(sourceId)}/resume`, { method: "POST", body: JSON.stringify(payload) });
    state.trainId = response.task.id;
    state.resumeSourceId = response.task.id;
    localStorage.setItem("jiqi.trainId", response.task.id);
    localStorage.setItem("jiqi.resumeSource", response.task.id);
    renderTraining(response.task);
    toast(`续训任务 ${state.trainId} 已启动`);
    await loadTasks();
  } catch (error) {
    errorBox.textContent = error.message;
  } finally {
    button.disabled = false;
    $("#train-continue").disabled = false;
  }
}
function renderEvaluation(job) {
  $("#evaluation-empty").hidden = Boolean(job);
  $("#evaluation-running").hidden = !job;
  if (!job) { $("#evaluation-results").hidden = true; return; }
  state.evaluationId = job.id;
  $("#evaluation-stage").textContent = job.stage || "—";
  const status = $("#evaluation-status");
  status.outerHTML = statusBadge(job.status).replace('class="badge ', 'id="evaluation-status" class="badge ');
  $("#evaluation-task-id").textContent = `${job.id} · ${job.config?.model_name || ""}`;
  $("#evaluation-batch").textContent = job.batch ? `批次 ${job.batch} / ${job.batches}` : "准备数据";
  $("#evaluation-progress").style.width = `${Math.max(0, Math.min(100, Number(job.progress) || 0))}%`;
  renderLogs($("#evaluation-logs"), (job.logs || []).slice(-30));
  renderError($("#evaluation-error"), job);
  if (job.result) renderEvaluationResults(job.result);
  else $("#evaluation-results").hidden = true;
}

function renderEvaluationResults(result) {
  $("#evaluation-results").hidden = false;
  const context = $("#evaluation-context");
  context.className = `result-context ${result.quick ? "quick" : ""}`;
  const split = result.split?.sha256 ? ` · 划分 ${result.split.sha256.slice(0, 12)}` : "";
  context.innerHTML = `<strong>${result.quick ? "快速验证 · 非完整测试集指标" : "完整测试集结果"}</strong><span>${escapeHtml(result.scope_label)} · ${escapeHtml(result.model_name)} · ${escapeHtml(result.architecture || "")} · ${escapeHtml(result.device)}${split}</span>`;
  $("#metric-accuracy").textContent = formatPercent(result.pixel_accuracy);
  $("#metric-miou").textContent = formatPercent(result.miou);
  $("#metric-class-count").textContent = `${result.evaluated_classes} / 13 个 union > 0 类别`;
  $("#metric-samples").textContent = `${numberFormat.format(result.sample_count)} / ${numberFormat.format(result.total_test_count)}`;
  $("#metric-pixels").textContent = numberFormat.format(result.total_pixels);
  $("#iou-list").innerHTML = result.per_class.map(item => {
    const included = item.included && typeof item.iou === "number";
    return `<div class="iou-row"><div class="iou-name"><b>${String(item.id).padStart(2, "0")}</b>${escapeHtml(item.name)} <span>${escapeHtml(item.english)}</span></div><div class="iou-bar"><i style="width:${included ? item.iou * 100 : 0}%"></i></div><div class="iou-value ${included ? "" : "excluded"}">${included ? formatPercent(item.iou) : "未出现"}</div></div>`;
  }).join("");
  $("#triptychs").innerHTML = (result.samples || []).map((sample, index) => `<article class="triptych-card">
    <div class="triptych-heading"><strong>样本 ${String(index + 1).padStart(2, "0")} · ${escapeHtml(sample.name)}</strong><span>test index ${sample.index}</span></div>
    <div class="triptych-grid">
      ${imagePanel(sample.rgb, "真实 RGB", "512 × 384", `${sample.name} 原始 RGB`)}
      ${imagePanel(sample.ground_truth, "Ground Truth", "CARLA 色彩映射", `${sample.name} 真实标签`)}
      ${imagePanel(sample.prediction, "模型预测", "ARGMAX · 13 CLASSES", `${sample.name} 模型预测`)}
    </div>
  </article>`).join("");
}

function imagePanel(source, label, note, alt) {
  return `<div class="image-panel"><img src="${escapeHtml(source)}" alt="${escapeHtml(alt)}" loading="lazy"><div class="image-label"><span>${label}</span><span>${note}</span></div></div>`;
}

async function submitEvaluation(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const button = $("#evaluate-submit");
  const errorBox = $("#evaluate-form-error");
  errorBox.textContent = "";
  button.disabled = true;
  try {
    const data = new FormData(form);
    const payload = {
      model_id: data.get("model_id"), device: data.get("device"), mode: data.get("mode"),
      sample_limit: Number(data.get("sample_limit")),
    };
    const response = await api("/api/evaluate", { method: "POST", body: JSON.stringify(payload) });
    state.evaluationId = response.task.id;
    renderEvaluation(response.task);
    toast(`评估任务 ${state.evaluationId} 已启动`);
    await loadTasks();
  } catch (error) {
    errorBox.textContent = error.message;
  } finally {
    button.disabled = false;
  }
}

/* ---------------- 预测 ---------------- */
function setupDropzone() {
  const input = $("#predict-file");
  const zone = $("#dropzone");
  const choose = () => input.click();
  zone.addEventListener("click", choose);
  zone.addEventListener("keydown", event => { if (event.key === "Enter" || event.key === " ") choose(); });
  zone.addEventListener("dragover", event => { event.preventDefault(); zone.classList.add("dragover"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("dragover"));
  zone.addEventListener("drop", event => {
    event.preventDefault();
    zone.classList.remove("dragover");
    if (event.dataTransfer.files?.[0]) acceptPredictFile(event.dataTransfer.files[0]);
  });
  input.addEventListener("change", () => { if (input.files?.[0]) acceptPredictFile(input.files[0]); });
  $("#predict-clear").addEventListener("click", clearPredictFile);
  $("#predict-opacity").addEventListener("input", event => {
    const value = Number(event.target.value);
    $("#opacity-value").textContent = `${value}%`;
    $("#predict-image-mask").style.opacity = String(value / 100);
  });
  $$(".viewer-tab").forEach(tab => tab.addEventListener("click", () => {
    state.viewerMode = tab.dataset.mode;
    $$(".viewer-tab").forEach(item => item.classList.toggle("active", item === tab));
    applyViewerMode();
  }));
  $("#download-overlay").addEventListener("click", downloadOverlay);
}

function acceptPredictFile(file) {
  const errorBox = $("#predict-error");
  errorBox.textContent = "";
  if (!["image/png", "image/jpeg"].includes(file.type)) { errorBox.textContent = "仅支持 PNG / JPEG"; return; }
  if (file.size > 10 * 1024 * 1024) { errorBox.textContent = "图片大小超过 10 MB"; return; }
  state.predictFile = file;
  const reader = new FileReader();
  reader.onload = () => {
    const source = String(reader.result);
    state.predictFileData = source;
    $("#predict-thumb").hidden = false;
    $("#predict-thumb-img").src = source;
    $("#predict-file-name").textContent = file.name;
    $("#predict-file-size").textContent = `${(file.size / 1024).toFixed(1)} KB · ${file.type}`;
    $("#dropzone").hidden = true;
  };
  reader.onerror = () => { errorBox.textContent = "读取文件失败"; };
  reader.readAsDataURL(file);
}

function clearPredictFile() {
  state.predictFile = null;
  state.predictFileData = null;
  $("#predict-file").value = "";
  $("#predict-thumb").hidden = true;
  $("#dropzone").hidden = false;
}

function renderPredictProgress(job) {
  const progress = Math.max(0, Math.min(100, Number(job?.progress) || 0));
  $("#predict-progress-bar").style.width = `${progress}%`;
  $("#predict-progress-value").textContent = `${Math.round(progress)}%`;
  const failed = ["failed", "interrupted"].includes(job?.status);
  const phase = failed ? "error" : (job?.status === "completed" ? "complete" : (job?.phase || "upload"));
  $("#predict-progress-stage").textContent = failed ? `错误：${job.stage || "预测失败"}` : (job?.stage || "等待后端阶段");
  $("#predict-progress").classList.toggle("error", failed);
  const order = ["upload", "model", "inference", "result", "complete"];
  const currentIndex = order.indexOf(phase);
  $$("#predict-steps li").forEach(item => {
    const index = order.indexOf(item.dataset.phase);
    item.classList.toggle("done", currentIndex > index || phase === "complete");
    item.classList.toggle("active", currentIndex === index && phase !== "complete");
    item.classList.toggle("error", failed && index === Math.max(0, order.indexOf(job?.phase || "upload")));
  });
  $("#predict-progress-error").textContent = failed ? (job.error || "预测失败，可修改输入后重试。") : "";
  if (failed) {
    $("#predict-status").textContent = "失败";
    $("#predict-status").className = "badge danger";
  } else if (job?.status === "running") {
    $("#predict-status").textContent = "处理中";
    $("#predict-status").className = "badge info";
  }
}

async function submitPrediction(event) {
  event.preventDefault();
  const errorBox = $("#predict-error");
  errorBox.textContent = "";
  $("#predict-progress-error").textContent = "";
  if (!state.predictFileData) { errorBox.textContent = "请先选择 PNG / JPEG 图片"; return; }
  const button = $("#predict-submit");
  button.disabled = true;
  let started = false;
  try {
    const response = await api("/api/predict", {
      method: "POST",
      body: JSON.stringify({
        async: true,
        model_id: $("#predict-model").value,
        image: state.predictFileData,
        opacity: Number($("#predict-opacity").value) / 100,
      }),
    });
    started = true;
    state.predictTaskId = response.task.id;
    localStorage.setItem("jiqi.predictTaskId", response.task.id);
    renderPredictProgress(response.task);
    toast(`预测任务 ${response.task.id} 已提交`);
    await loadTasks();
  } catch (error) {
    errorBox.textContent = error.message;
    $("#predict-status").textContent = "失败";
    $("#predict-status").className = "badge danger";
  } finally {
    button.disabled = started;
  }
}

function renderPrediction(result) {
  state.predictResult = result;
  $("#predict-empty").hidden = true;
  $("#predict-result").hidden = false;
  $("#predict-status").textContent = "已完成";
  $("#predict-status").className = "badge success";
  $("#predict-image-original").src = result.images.original;
  $("#predict-image-mask").src = result.images.prediction;
  $("#predict-image-mask").style.opacity = String(($("#predict-opacity").value || 55) / 100);
  $("#download-prediction").href = result.images.prediction;
  $("#download-prediction").setAttribute("download", `prediction-${result.task_id}.png`);
  $("#predict-meta").innerHTML = `
    <div><span>模型</span><strong>${escapeHtml(result.model_name)}</strong></div>
    <div><span>架构</span><strong>${escapeHtml(ARCH_LABELS[result.architecture] || result.architecture)}</strong></div>
    <div><span>输入尺寸</span><strong>${result.original_size.width} × ${result.original_size.height}</strong></div>
    <div><span>推理耗时</span><strong>${result.inference_ms} ms</strong></div>
    <div><span>设备</span><strong>${escapeHtml(result.device)}</strong></div>
    <div><span>权重轮次</span><strong>${result.checkpoint_epoch ?? "—"}</strong></div>`;
  $("#predict-distribution").innerHTML = result.distribution.map(item =>
    `<div class="dist-row"><span>${String(item.id).padStart(2, "0")} ${escapeHtml(item.name)}</span><div class="dist-bar"><i style="width:${(item.ratio * 100).toFixed(1)}%;background:${classInfo[item.id][1]}"></i></div><em>${(item.ratio * 100).toFixed(1)}%</em></div>`
  ).join("");
  applyViewerMode();
  window.scrollTo({ top: 0, behavior: reducedMotion.matches ? "auto" : "smooth" });
}

function applyViewerMode() {
  const original = $("#predict-image-original");
  const mask = $("#predict-image-mask");
  if (state.viewerMode === "original") { original.style.visibility = "visible"; mask.style.visibility = "hidden"; }
  else if (state.viewerMode === "prediction") { original.style.visibility = "hidden"; mask.style.visibility = "visible"; }
  else { original.style.visibility = "visible"; mask.style.visibility = "visible"; }
}

async function loadPredictions() {
  try {
    const data = await api("/api/predictions");
    if (!state.predictResult && data.predictions?.length) {
      renderPrediction(data.predictions[0]);
      $("#predict-status").textContent = "上次结果";
    }
  } catch { /* 最近结果不是关键路径 */ }
}

function downloadOverlay() {
  const result = state.predictResult;
  if (!result) return;
  const original = new Image();
  const mask = new Image();
  let loaded = 0;
  const draw = () => {
    loaded += 1;
    if (loaded < 2) return;
    const canvas = document.createElement("canvas");
    canvas.width = mask.naturalWidth || 512;
    canvas.height = mask.naturalHeight || 384;
    const context = canvas.getContext("2d");
    context.drawImage(original, 0, 0, canvas.width, canvas.height);
    context.globalAlpha = Number($("#predict-opacity").value) / 100;
    context.drawImage(mask, 0, 0, canvas.width, canvas.height);
    context.globalAlpha = 1;
    const link = document.createElement("a");
    link.download = `overlay-${result.task_id}.png`;
    link.href = canvas.toDataURL("image/png");
    link.click();
  };
  original.onload = draw;
  mask.onload = draw;
  original.src = result.images.original;
  mask.src = result.images.prediction;
}

/* ---------------- 任务轮询 ---------------- */
function noticeTaskTransitions(tasks) {
  tasks.forEach(job => {
    const previous = state.statuses[job.id];
    if (state.statusesReady && previous === "running" && job.status === "completed" && job.kind !== "predict") {
      toast(`${job.title || job.kind} ${job.id} 已完成`);
      if (job.kind === "train") loadModels();
    }
    if (state.statusesReady && previous === "running" && job.status === "paused") {
      toast(`训练已安全暂停：${job.id}`);
      loadModels();
    }
    if (state.statusesReady && previous === "running" && job.status === "failed") {
      toast(`${job.title || job.kind}失败：${job.error || "请查看详情"}`, "error");
    }
    state.statuses[job.id] = job.status;
  });
  state.statusesReady = true;
}

async function loadTasks() {
  if (state.polling) return;
  state.polling = true;
  try {
    const data = await api("/api/tasks");
    state.tasks = data.tasks;
    const activeTrain = data.active?.kind === "train" ? data.active.id : null;
    const preferredTrain = activeTrain || state.trainId || localStorage.getItem("jiqi.trainId");
    state.trainId = data.tasks.some(task => task.kind === "train" && task.id === preferredTrain)
      ? preferredTrain
      : (data.tasks.find(task => task.kind === "train")?.id || null);
    state.evaluationId = data.tasks.find(task => task.kind === "evaluate")?.id || null;
    const train = data.tasks.find(task => task.id === state.trainId) || null;
    const evaluation = data.tasks.find(task => task.id === state.evaluationId) || null;
    renderGlobal(data.active, data.external);
    renderTraining(train);
    renderEvaluation(evaluation);
    if (!state.predictTaskId && data.active?.kind === "predict") state.predictTaskId = data.active.id;
    const prediction = data.tasks.find(task => task.kind === "predict" && task.id === state.predictTaskId) || null;
    if (prediction) {
      renderPredictProgress(prediction);
      if (prediction.status === "completed" && prediction.result && state.predictResult?.task_id !== prediction.result.task_id) {
        renderPrediction(prediction.result);
        toast(`推理完成：${prediction.result.inference_ms} ms`);
      }
    }
    noticeTaskTransitions(data.tasks);
    state.pollErrors = 0;
  } catch (error) {
    console.error("任务轮询失败", error);
    state.pollErrors += 1;
    if (state.pollErrors === 1) $("#global-status").innerHTML = '<span class="status-dot"></span><span>本地服务连接中断</span>';
  } finally {
    state.polling = false;
  }
}

/* ---------------- 事件 ---------------- */
function bindEvents() {
  $$("[data-view]").forEach(item => item.addEventListener("click", () => switchView(item.dataset.view)));
  $("#nav-toggle").addEventListener("click", () => {
    const opened = $("#site-nav").classList.toggle("open");
    $("#nav-toggle").setAttribute("aria-expanded", String(opened));
  });
  $("#overview-refresh").addEventListener("click", () => loadOverview(true));
  $("#models-refresh").addEventListener("click", loadModels);
  $("#train-quick").addEventListener("change", event => { $("#train-limits").hidden = !event.target.checked; });
  $("#early-enabled").addEventListener("change", event => { $("#early-fields").hidden = !event.target.checked; });
  $("#optimizer").addEventListener("change", event => {
    $("#momentum-field").hidden = event.target.value !== "sgd";
    $("#summary-opt").textContent = event.target.options[event.target.selectedIndex].text;
  });
  $("#scheduler").addEventListener("change", renderSchedulerFields);
  $$(".ratio-row input[type=range]").forEach(input => input.addEventListener("input", event => {
    const key = event.target.closest(".ratio-row").dataset.split;
    setRatioValue(key, event.target.value);
  }));
  ["train", "val", "test"].forEach(key => {
    const number = $(`#ratio-${key}`);
    number.addEventListener("input", event => setRatioValue(key, event.target.value));
    number.addEventListener("change", event => { if (!event.target.value.trim()) setRatioValue(key, 1); });
  });
  $("#aug-save").addEventListener("click", saveAugmentation);
  $("#device-refresh-client").addEventListener("click", () => detectClientDevice());
  $("#device-refresh-backend").addEventListener("click", () => loadDevice(true));
  ["#aug-flip", "#aug-crop", "#aug-color", "#aug-erase"].forEach(selector => $(selector).addEventListener("change", markAugmentationDirty));
  $("#aug-rotation").addEventListener("input", event => setAugRotation(event.target.value));
  $("#aug-rotation-number").addEventListener("input", event => setAugRotation(event.target.value));
  $("#split-execute").addEventListener("click", executeSplit);
  $("#arch-grid").addEventListener("click", event => {
    if (event.target.closest("[data-retry-architectures]")) { loadArchitectures(); return; }
    const card = event.target.closest(".arch-card");
    if (card) selectArchitecture(card.dataset.arch);
  });
  $("#arch-use").addEventListener("click", () => {
    switchView("training");
    $("#train-arch-badge").textContent = ARCH_LABELS[selectedArchitecture()];
    $("#summary-arch").textContent = ARCH_LABELS[selectedArchitecture()];
  });
  $("#train-form").addEventListener("submit", submitTraining);
  $("#checkpoint-interval").addEventListener("input", updateCheckpointPlan);
  $('[name="epochs"]', $("#train-form")).addEventListener("input", updateCheckpointPlan);
  $("#train-pause").addEventListener("click", pauseTraining);
  $("#resume-submit").addEventListener("click", resumeTraining);
  $("#train-continue").addEventListener("click", resumeTraining);
  $("#resume-history").addEventListener("click", openResumeHistory);
  $("#resume-source-task").addEventListener("change", event => chooseResumeSource(event.target.value));
  $("#evaluate-form").addEventListener("submit", submitEvaluation);
  $("#evaluate-mode").addEventListener("change", event => {
    const quick = event.target.value === "quick";
    $("#evaluate-limit-label").hidden = !quick;
    $("#evaluation-scope-hint").textContent = quick
      ? "快速模式固定使用 test split 前 N 个真实样本，结果不代表完整测试集表现。"
      : "完整模式遍历 test split 全部真实样本；仅前 6 个样本生成三联图，指标仍覆盖全部样本。";
  });
  $("#predict-form").addEventListener("submit", submitPrediction);
  setupDropzone();
}

async function initialize() {
  renderPalette();
  renderSchedulerFields();
  updateCheckpointPlan();
  bindEvents();
  switchView(location.hash.slice(1) in viewNames ? location.hash.slice(1) : "home");
  await Promise.all([loadOverview(), loadArchitectures(), loadModels(), loadTasks(), detectClientDevice(), loadDevice()]);
  setInterval(loadTasks, 1500);
}

document.addEventListener("DOMContentLoaded", initialize);
