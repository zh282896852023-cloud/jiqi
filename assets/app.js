"use strict";

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const numberFormat = new Intl.NumberFormat("zh-CN");
const viewNames = { home: "首页", overview: "数据集", training: "实验室", models: "模型管理", evaluation: "测试评估", about: "关于" };
const appViews = new Set(["overview", "training", "models", "evaluation"]);
const classInfo = [
  ["未标注", "#000000"], ["建筑", "#464646"], ["栅栏", "#be9999"], ["其他", "#faaaa0"],
  ["行人", "#dc143c"], ["杆", "#999999"], ["道路标线", "#9dea32"], ["道路", "#804080"],
  ["人行道", "#f423e8"], ["植被", "#6b8e23"], ["车辆", "#00008e"], ["墙", "#66669c"], ["交通标志", "#dcdc00"],
];
const state = {
  overview: null,
  models: [],
  tasks: [],
  trainId: null,
  evaluationId: null,
  statuses: {},
  statusesReady: false,
  polling: false,
  pollErrors: 0,
};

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

function formatPercent(value) {
  return typeof value === "number" && Number.isFinite(value) ? `${(value * 100).toFixed(2)}%` : "—";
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

function toast(message, type = "info") {
  const item = document.createElement("div");
  item.className = `toast ${type}`;
  item.textContent = message;
  $("#toast-region").append(item);
  setTimeout(() => item.remove(), 5000);
}

function statusBadge(status) {
  const map = {
    running: ["info", "运行中"], completed: ["success", "已完成"], failed: ["danger", "失败"],
    interrupted: ["warning", "已中断"], queued: ["neutral", "排队中"],
  };
  const [kind, text] = map[status] || ["neutral", status || "等待任务"];
  return `<span class="badge ${kind}">${escapeHtml(text)}</span>`;
}

function switchView(name) {
  if (!viewNames[name]) return;
  $$(".view").forEach(view => view.classList.toggle("active", view.id === `view-${name}`));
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
  if (window.JiqiGlobe) window.JiqiGlobe.setActive(name === "home");
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function closeNav() {
  $("#site-nav").classList.remove("open");
  $("#nav-toggle").setAttribute("aria-expanded", "false");
}

function renderPalette() {
  $("#class-palette").innerHTML = classInfo.map(([name, color], index) =>
    `<div class="class-chip"><i style="background:${color}"></i><b>${String(index).padStart(2, "0")}</b><span>${name}</span></div>`
  ).join("");
}

async function loadOverview(showMessage = false) {
  try {
    const data = await api("/api/overview");
    state.overview = data;
    renderOverview(data);
    if (showMessage) toast("已重新读取数据与环境状态");
  } catch (error) {
    if (showMessage) toast(error.message, "error");
  }
}

function renderOverview(data) {
  const { counts, total, missing_pairs: missing } = data.dataset;
  $("#train-count").textContent = numberFormat.format(counts.train);
  $("#val-count").textContent = numberFormat.format(counts.val);
  $("#test-count").textContent = numberFormat.format(counts.test);
  $("#total-count").textContent = numberFormat.format(total);
  ["train", "val", "test"].forEach(split => { $(`#split-${split}`).style.width = `${counts[split] / total * 100}%`; });
  const integrity = $("#integrity-badge");
  integrity.textContent = missing === 0 ? "文件完整" : `${missing} 对文件缺失`;
  integrity.className = `badge ${missing === 0 ? "success" : "danger"}`;
  $("#csv-path").textContent = data.paths.csv;
  $("#csv-path").title = data.paths.csv;
  const runtime = data.runtime;
  $("#gpu-name").textContent = runtime.cuda_available ? runtime.gpu_name : "CPU 可用";
  $("#gpu-name").title = runtime.gpu_name || "未检测到 CUDA GPU";
  $("#cuda-note").textContent = runtime.runtime_error || (runtime.cuda_available ? "CUDA 可用 · GPU 优先" : "CUDA 不可用 · 使用 CPU");
  $("#torch-version").textContent = runtime.torch_version || "读取失败";
  $("#cuda-version").textContent = runtime.cuda_version || "—";
  $("#python-version").textContent = runtime.python_version || "—";
  const checkpoint = runtime.checkpoint;
  $("#original-checkpoint").textContent = checkpoint
    ? `第 ${checkpoint.epoch ?? "?"} 轮 · val loss ${formatNumber(checkpoint.val_loss, 6)}`
    : (data.original_model_available ? "文件可用" : "不可用");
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
      : (model.id === "original" ? '<span class="badge info">既有权重</span>' : '<span class="badge success">完整训练产物</span>');
    const download = model.available
      ? `<a class="download-link" href="/api/models/${encodeURIComponent(model.id)}/download"><svg><use href="#i-download"/></svg>下载 .pth</a>`
      : '<span class="muted">文件不可用</span>';
    return `<tr>
      <td><div class="model-name"><strong>${escapeHtml(model.name)}</strong><span>${escapeHtml(model.id)} · ${escapeHtml(formatDate(model.created_at))}</span></div></td>
      <td><div class="model-scope">${typeBadge}<small>${escapeHtml(model.scope_label || model.source || "—")}</small></div></td>
      <td class="number-cell">${model.best_epoch ?? "—"}</td>
      <td class="number-cell">${formatNumber(model.val_loss, 6)}</td>
      <td>${escapeHtml(model.device || "原项目记录")}</td>
      <td class="number-cell">${model.size_bytes ? `${(model.size_bytes / 1024 / 1024).toFixed(2)} MB` : "—"}</td>
      <td>${download}</td>
    </tr>`;
  }).join("");
}

function renderModelOptions(models) {
  const select = $("#evaluate-model");
  const previous = select.value || "original";
  select.replaceChildren();
  models.filter(model => model.available).forEach(model => {
    const option = document.createElement("option");
    option.value = model.id;
    option.textContent = `${model.name}${model.quick ? "（仅流程验证）" : ""}`;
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
}

function renderGlobal(active) {
  const status = $("#global-status");
  if (active) {
    status.innerHTML = `<span class="status-dot running"></span><span>${escapeHtml(active.id)} · ${escapeHtml(active.stage)}</span>`;
  } else {
    status.innerHTML = '<span class="status-dot idle"></span><span>无运行任务</span>';
  }
  $("#train-submit").disabled = Boolean(active);
  $("#evaluate-submit").disabled = Boolean(active);
}

function renderTraining(job) {
  $("#train-empty").hidden = Boolean(job);
  $("#train-process").hidden = !job;
  $("#train-status").outerHTML = statusBadge(job?.status).replace('class="badge ', 'id="train-status" class="badge ');
  if (!job) {
    $("#train-logs").innerHTML = '<div class="terminal-placeholder">等待真实任务输出……</div>';
    return;
  }
  state.trainId = job.id;
  $("#train-task-id").textContent = job.id;
  $("#train-device").textContent = `${String(job.config.device).toUpperCase()} · batch ${job.config.batch_size} · lr ${job.config.learning_rate}`;
  $("#train-stage").textContent = job.stage || "—";
  $("#train-batch").textContent = job.batch ? `批次 ${job.batch} / ${job.batches}` : `轮次 ${job.epoch || 0} / ${job.epochs || job.config.epochs}`;
  const progress = Math.max(0, Math.min(100, Number(job.progress) || 0));
  $("#train-progress").style.width = `${progress}%`;
  $("#train-progress-text").textContent = `${progress.toFixed(1)}%`;
  const scope = job.result?.scope_label || (job.config.quick
    ? `快速验证：train 前 ${job.config.train_limit}，val 前 ${job.config.val_limit}`
    : "完整 train / val 数据集");
  $("#train-scope").textContent = scope;
  renderLossChart(job.history || []);
  $("#epoch-strip").innerHTML = (job.history || []).map(item =>
    `<div class="epoch-chip"><b>EPOCH ${item.epoch}</b><span>${formatNumber(item.val_loss, 4)}</span></div>`
  ).join("");
  renderLogs($("#train-logs"), job.logs || []);
  const result = $("#train-result");
  if (job.result) {
    result.hidden = false;
    result.className = `result-banner ${job.result.quick ? "warning" : ""}`;
    result.innerHTML = `<strong>${job.result.quick ? "快速验证产物已保存（非正式模型）" : "训练产物已保存"}</strong><br>最佳轮次 ${job.result.best_epoch} · 最佳 val loss ${formatNumber(job.result.best_val_loss, 6)} · 可在模型管理中下载`;
  } else {
    result.hidden = true;
  }
  renderError($("#train-error"), job);
}

function renderLossChart(history) {
  const svg = $("#loss-chart");
  if (!history.length) {
    svg.innerHTML = '<text class="chart-empty" x="320" y="110" text-anchor="middle">完成第一轮后显示真实损失曲线</text>';
    return;
  }
  const width = 640, height = 230, left = 45, right = 18, top = 15, bottom = 28;
  const plotWidth = width - left - right, plotHeight = height - top - bottom;
  const maxValue = Math.max(...history.flatMap(item => [item.train_loss, item.val_loss]), 0.001) * 1.12;
  const x = index => left + (history.length === 1 ? plotWidth / 2 : index / (history.length - 1) * plotWidth);
  const y = value => top + (1 - value / maxValue) * plotHeight;
  const trainPoints = history.map((item, index) => `${x(index)},${y(item.train_loss)}`).join(" ");
  const valPoints = history.map((item, index) => `${x(index)},${y(item.val_loss)}`).join(" ");
  const grid = Array.from({ length: 5 }, (_, index) => {
    const gy = top + index / 4 * plotHeight;
    const value = maxValue * (1 - index / 4);
    return `<line class="grid" x1="${left}" y1="${gy}" x2="${width - right}" y2="${gy}"/><text class="axis-label" x="${left - 8}" y="${gy + 3}" text-anchor="end">${value.toFixed(3)}</text>`;
  }).join("");
  const labels = history.map((item, index) => {
    if (history.length > 12 && index % Math.ceil(history.length / 12) !== 0 && index !== history.length - 1) return "";
    return `<text class="axis-label" x="${x(index)}" y="${height - 8}" text-anchor="middle">${item.epoch}</text>`;
  }).join("");
  const trainDots = history.map((item, index) => `<circle class="train-point" cx="${x(index)}" cy="${y(item.train_loss)}" r="3"><title>Epoch ${item.epoch} · Train ${formatNumber(item.train_loss)}</title></circle>`).join("");
  const valDots = history.map((item, index) => `<circle class="val-point" cx="${x(index)}" cy="${y(item.val_loss)}" r="3"><title>Epoch ${item.epoch} · Val ${formatNumber(item.val_loss)}</title></circle>`).join("");
  svg.innerHTML = `${grid}${labels}<polyline class="train-line" points="${trainPoints}"/><polyline class="val-line" points="${valPoints}"/>${trainDots}${valDots}`;
}

function renderLogs(element, logs) {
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

function renderEvaluation(job) {
  $("#evaluation-empty").hidden = Boolean(job);
  $("#evaluation-running").hidden = !job;
  if (!job) {
    $("#evaluation-results").hidden = true;
    return;
  }
  state.evaluationId = job.id;
  $("#evaluation-stage").textContent = job.stage || "—";
  $("#evaluation-status").outerHTML = statusBadge(job.status).replace('class="badge ', 'id="evaluation-status" class="badge ');
  $("#evaluation-task-id").textContent = `${job.id} · ${job.config.model_name}`;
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
  context.innerHTML = `<strong>${result.quick ? "快速验证结果 · 非完整测试集指标" : "完整测试集结果"}</strong><span>${escapeHtml(result.scope_label)} · ${escapeHtml(result.model_name)} · ${escapeHtml(result.device)}</span>`;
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

function noticeTaskTransitions(tasks) {
  tasks.forEach(job => {
    const previous = state.statuses[job.id];
    if (state.statusesReady && previous === "running" && job.status === "completed") {
      toast(`${job.title} ${job.id} 已完成`);
      if (job.kind === "train") loadModels();
    }
    if (state.statusesReady && previous === "running" && job.status === "failed") {
      toast(`${job.title}失败：${job.error || "请查看详情"}`, "error");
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
    state.trainId = data.tasks.find(task => task.kind === "train")?.id || null;
    state.evaluationId = data.tasks.find(task => task.kind === "evaluate")?.id || null;
    const train = data.tasks.find(task => task.id === state.trainId) || null;
    const evaluation = data.tasks.find(task => task.id === state.evaluationId) || null;
    renderGlobal(data.active);
    renderTraining(train);
    renderEvaluation(evaluation);
    noticeTaskTransitions(data.tasks);
    state.pollErrors = 0;
  } catch (error) {
    state.pollErrors += 1;
    if (state.pollErrors === 1) $("#global-status").innerHTML = '<span class="status-dot"></span><span>本地服务连接中断</span>';
  } finally {
    state.polling = false;
  }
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
      epochs: Number(data.get("epochs")), batch_size: Number(data.get("batch_size")),
      learning_rate: Number(data.get("learning_rate")), device: data.get("device"), quick,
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

function bindEvents() {
  $$("[data-view]").forEach(item => item.addEventListener("click", () => switchView(item.dataset.view)));
  $("#nav-toggle").addEventListener("click", () => {
    const opened = $("#site-nav").classList.toggle("open");
    $("#nav-toggle").setAttribute("aria-expanded", String(opened));
  });
  $("#overview-refresh").addEventListener("click", () => loadOverview(true));
  $("#models-refresh").addEventListener("click", loadModels);
  $("#train-quick").addEventListener("change", event => { $("#train-limits").hidden = !event.target.checked; });
  $("#evaluate-mode").addEventListener("change", event => {
    const quick = event.target.value === "quick";
    $("#evaluate-limit-label").hidden = !quick;
    $("#evaluation-scope-hint").textContent = quick
      ? "快速模式固定使用 test split 前 N 个真实样本，结果不代表完整测试集表现。"
      : "完整模式遍历 test split 全部真实样本；仅前 6 个样本生成三联图，指标仍覆盖全部样本。";
  });
  $("#train-form").addEventListener("submit", submitTraining);
  $("#evaluate-form").addEventListener("submit", submitEvaluation);
}

async function initialize() {
  renderPalette();
  bindEvents();
  switchView(location.hash.slice(1) in viewNames ? location.hash.slice(1) : "home");
  await Promise.all([loadOverview(), loadModels(), loadTasks()]);
  setInterval(loadTasks, 1200);
}

document.addEventListener("DOMContentLoaded", initialize);
