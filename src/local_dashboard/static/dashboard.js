const $ = (id) => document.getElementById(id);
const motionActions = new Set(["forward", "backward", "left", "right"]);
const viewModeLabels = {visible: "可见光", thermal: "热成像", fusion: "融合画面"};
let activeMotion = null;
let keepaliveTimer = null;
let previewTimer = null;
let lastDashboard = null;
const configPostDebounceMs = 250;

function setText(id, value) {
  const el = $(id);
  if (el) el.textContent = value;
}

function boolText(value) {
  return value ? "正常" : "异常";
}

function yesNo(value) {
  return value ? "是" : "否";
}

function fmtNumber(value, digits = 1) {
  const num = Number(value);
  return Number.isFinite(num) ? num.toFixed(digits) : "--";
}

function shortTime(value) {
  if (!value) return "--";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleTimeString();
}

function setPill(id, ok, label) {
  const el = $(id);
  if (!el) return;
  el.textContent = label;
  el.classList.remove("ok", "warn", "bad");
  el.classList.add(ok === true ? "ok" : ok === false ? "bad" : "warn");
}

async function fetchJSON(url, options = {}) {
  const response = await fetch(url, {cache: "no-store", ...options});
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.error || payload.message || `HTTP ${response.status}`);
  }
  return payload;
}

function thermalClass(text) {
  if (text === "YES") return "ok-text";
  if (text === "OFFLINE") return "bad-text";
  return "warn-text";
}

function updateViewButtons(mode) {
  document.querySelectorAll("[data-view-mode]").forEach((button) => {
    button.classList.toggle("active", button.dataset.viewMode === mode);
  });
}

function readDebugConfig() {
  return {
    dx: Number($("cfg-dx")?.value || 0),
    dy: Number($("cfg-dy")?.value || 0),
    scale: Number($("cfg-scale")?.value || 1),
    alpha: Number($("cfg-alpha")?.value || 0.35),
    thermal_confirm_threshold: Number($("cfg-threshold")?.value || 0.55),
    show_crosshair: Boolean($("cfg-crosshair")?.checked),
    show_debug_boxes: Boolean($("cfg-debug-boxes")?.checked),
  };
}

function renderDebugConfig(config = {}) {
  const dx = Number(config.dx ?? 0);
  const dy = Number(config.dy ?? 0);
  const scale = Number(config.scale ?? 1);
  const alpha = Number(config.alpha ?? 0.35);
  const threshold = Number(config.thermal_confirm_threshold ?? 0.55);

  if ($("cfg-dx")) $("cfg-dx").value = dx;
  if ($("cfg-dy")) $("cfg-dy").value = dy;
  if ($("cfg-scale")) $("cfg-scale").value = scale;
  if ($("cfg-alpha")) $("cfg-alpha").value = alpha;
  if ($("cfg-threshold")) $("cfg-threshold").value = threshold;
  if ($("cfg-crosshair")) $("cfg-crosshair").checked = Boolean(config.show_crosshair);
  if ($("cfg-debug-boxes")) $("cfg-debug-boxes").checked = Boolean(config.show_debug_boxes);

  setText("cfg-dx-value", dx.toFixed(0));
  setText("cfg-dy-value", dy.toFixed(0));
  setText("cfg-scale-value", scale.toFixed(2));
  setText("cfg-alpha-value", alpha.toFixed(2));
  setText("cfg-threshold-value", threshold.toFixed(2));
}

function updateDebugReadout(data) {
  const nearest = data?.nearest_target || {};
  const overlay = data?.thermal_overlay || {};
  setText("debug-status", data?.thermal_status_text || "--");
  setText("debug-region-mean", nearest.thermal_region_mean ?? "--");
  setText("debug-region-threshold", overlay.thermal_confirm_threshold ?? "--");
  setText(
    "debug-config-path",
    data?.thermal_overlay_status?.runtime_config_path || "/home/sunrise/Car/video_demo/thermal_overlay_config.json",
  );
}

function updateDashboard(data) {
  lastDashboard = data;
  setPill("camera-pill", data.camera_ok, `CAMERA ${data.camera_ok ? "OK" : "ERR"}`);
  setPill("yolo-pill", data.yolo_ok, `YOLO ${data.yolo_ok ? "OK" : "WARN"}`);
  setPill("l610-pill", data.l610_online, `L610 ${data.l610_online ? "ONLINE" : "OFFLINE"}`);

  setText("display-fps", `FPS ${fmtNumber(data.display_fps)}`);
  setText("video-resolution", `${data.stream_width || "--"} × ${data.stream_height || "--"}`);
  setText("yolo-state", data.yolo_ok ? "OK" : "未就绪");
  setText("person-count", data.person_count ?? "--");
  setText("camera-ok", boolText(data.camera_ok));
  setText("lidar-ok", boolText(data.lidar_ok));
  setText("thermal-ok", boolText(data.thermal_ok));
  setText("yolo-fps", fmtNumber(data.yolo_fps));
  setText("camera-fps", fmtNumber(data.display_fps));
  setText("drive-mode", data.mode || "--");

  const nearest = data.nearest_target || {};
  setText("nearest-class", nearest.class_name || "--");
  setText("nearest-distance", nearest.distance_m == null ? "--" : `${fmtNumber(nearest.distance_m, 2)} m`);

  const mode = data.view_mode || "fusion";
  const thermalText = data.thermal_status_text || "NO";
  setText("view-mode-label", data.view_mode_label || viewModeLabels[mode] || mode);
  setText("view-mode-mini", data.view_mode_label || viewModeLabels[mode] || mode);
  setText("view-mode-hint", data.view_mode_hint || "");
  setText("thermal-confirm", thermalText);
  setText("thermal-confirm-mini", thermalText);
  setText("thermal-score", fmtNumber(data.thermal_person_score, 3));
  setText("thermal-alpha-mini", fmtNumber(data.thermal_overlay?.alpha, 2));
  setText(
    "thermal-params",
    `dx:${data.thermal_overlay?.dx ?? "--"} dy:${data.thermal_overlay?.dy ?? "--"} s:${fmtNumber(data.thermal_overlay?.scale, 2)} a:${fmtNumber(data.thermal_overlay?.alpha, 2)}`,
  );
  $("thermal-confirm")?.classList.remove("ok-text", "warn-text", "bad-text");
  $("thermal-confirm")?.classList.add(thermalClass(thermalText));
  updateViewButtons(mode);
  renderDebugConfig(data.thermal_overlay || {});
  updateDebugReadout(data);

  const l610 = data.l610 || {};
  const l610Network = l610.network || {};
  setText("l610-online", yesNo(l610.agent_running ?? data.l610_online));
  setText("cloud-connected", yesNo(l610.cloud_connected));
  setText("cloud-mode", l610.cloud_mode || "--");
  setText("command-backend", l610.command_backend || "unknown");
  setText(
    "network-mode",
    l610.network_interface
      || l610Network.candidate_l610_interface
      || l610Network.default_interface
      || l610.network_mode
      || "unknown",
  );
  setText("last-heartbeat-at", shortTime(l610.last_heartbeat_at));
  setText("last-status-at", shortTime(l610.last_status_upload_at || l610.last_status_at));
  setText("last-command-at", shortTime(l610.last_command_at));
  setText("last-snapshot-at", shortTime(l610.last_snapshot_upload_at || l610.last_snapshot_at));
  setText("last-alarm-at", shortTime(l610.last_alarm_at));
  setText("failure-count", l610.upload_fail_count ?? l610.consecutive_failures ?? 0);
  setText("command-fail-count", l610.command_fail_count ?? 0);
  setText("remote-supervision", yesNo(l610.remote_alarm_enabled ?? l610.remote_supervision));
  setText("cloud-base-url", l610.cloud_base_url || "--");

  const storage = data.storage || {};
  setText("storage-path", storage.path || "存储路径 --");
  setText("storage-free", `剩余 ${fmtNumber(storage.free_gb, 2)} GB`);
  setText("retention-hours", `保留 ${storage.retention_hours || "--"} 小时`);
  setText("recording-state", data.recording ? "录像中" : "录像待机");

  const alarm = data.last_alarm;
  setText(
    "last-alarm",
    alarm
      ? `${shortTime(alarm.timestamp)} ${alarm.class_name} conf=${fmtNumber(alarm.confidence, 2)} dist=${alarm.distance_m ?? "--"}m`
      : "暂无报警",
  );
}

async function pollStatus() {
  try {
    const data = await fetchJSON("/api/dashboard/status");
    updateDashboard(data);
  } catch (err) {
    setPill("camera-pill", false, "CAMERA ERR");
    setText("control-feedback", `状态刷新失败：${err.message}`);
  }
}

async function pollDetections() {
  try {
    const data = await fetchJSON("/api/detections");
    const list = $("detection-list");
    const detections = data.detections || [];
    if (!detections.length) {
      list.innerHTML = '<div class="empty">暂无检测目标</div>';
      return;
    }
    list.innerHTML = detections.slice(0, 8).map((item) => `
      <div class="list-item">
        <strong>${item.class_name || "object"}</strong>
        <span>conf=${fmtNumber(item.confidence, 2)}</span>
        <span>distance=${item.distance_m == null ? "--" : fmtNumber(item.distance_m, 2) + "m"}</span>
        <span class="${thermalClass(item.thermal_status_text)}">Thermal: ${item.thermal_status_text || "NO"}</span>
        <span>score=${fmtNumber(item.thermal_person_score, 3)}</span>
      </div>
    `).join("");
  } catch (err) {
    $("detection-list").innerHTML = `<div class="empty">检测刷新失败：${err.message}</div>`;
  }
}

async function pollRecords() {
  try {
    const data = await fetchJSON("/api/records");
    const records = data.records || [];
    const list = $("records-list");
    if (!records.length) {
      list.innerHTML = '<div class="empty">暂无录像片段</div>';
      return;
    }
    list.innerHTML = records.slice(0, 10).map((item) => `
      <div class="list-item">
        <a href="${item.url}" target="_blank">${item.filename}</a>
        <div>${item.modified_at || "--"} · ${item.size_mb ?? "--"} MB</div>
      </div>
    `).join("");
  } catch (err) {
    $("records-list").innerHTML = `<div class="empty">录像列表失败：${err.message}</div>`;
  }
}

async function pollEvents() {
  try {
    const data = await fetchJSON("/api/events");
    const events = data.events || [];
    $("events-list").innerHTML = events.slice(0, 5).map((item) => `
      <div class="list-item">
        <strong>${item.type}</strong>
        <div>${shortTime(item.timestamp)} · conf=${fmtNumber(item.confidence, 2)} · dist=${item.distance_m ?? "--"}m</div>
      </div>
    `).join("");
  } catch (err) {
    $("events-list").innerHTML = `<div class="empty">事件刷新失败：${err.message}</div>`;
  }
}

async function setViewMode(mode) {
  try {
    const data = await fetchJSON("/api/view_mode", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({mode}),
    });
    updateViewButtons(data.view_mode);
    await pollStatus();
  } catch (err) {
    setText("control-feedback", `切换画面失败：${err.message}`);
  }
}

async function applyThermalConfig({persist = false, reset = false} = {}) {
  const payload = reset ? {reset: true, persist} : {...readDebugConfig(), persist};
  try {
    const data = await fetchJSON("/api/thermal_overlay_config", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload),
    });
    renderDebugConfig(data.config || {});
    setText("debug-status", data.saved ? "已保存" : "已应用");
    await pollStatus();
  } catch (err) {
    setText("debug-status", `失败：${err.message}`);
  }
}

function schedulePreview() {
  if (previewTimer) clearTimeout(previewTimer);
  previewTimer = setTimeout(() => applyThermalConfig({persist: false}), configPostDebounceMs);
}

async function setDebugPanelOpen(openState) {
  try {
    await fetchJSON("/api/thermal_overlay_config", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({debug_panel_open: Boolean(openState), persist: false}),
    });
  } catch (err) {
    setText("debug-status", `调试状态同步失败：${err.message}`);
  }
}

async function sendControl(action, source = "local_ap") {
  const payload = {action, source};
  try {
    const data = await fetchJSON("/api/local/control", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload),
    });
    setText("control-feedback", `${action}: ${data.ok ? "OK" : data.error || "失败"}`);
    return data;
  } catch (err) {
    setText("control-feedback", `${action}: ${err.message}`);
    return {ok: false, error: err.message};
  }
}

function startMotion(action, button) {
  stopMotion(false);
  activeMotion = {action, button};
  button.classList.add("active");
  sendControl(action);
  keepaliveTimer = setInterval(() => sendControl(action), 200);
}

function stopMotion(sendStop = true) {
  if (keepaliveTimer) {
    clearInterval(keepaliveTimer);
    keepaliveTimer = null;
  }
  if (activeMotion?.button) {
    activeMotion.button.classList.remove("active");
  }
  activeMotion = null;
  if (sendStop) sendControl("stop");
}

function bindControls() {
  document.querySelectorAll("[data-action]").forEach((button) => {
    const action = button.dataset.action;
    if (motionActions.has(action)) {
      button.addEventListener("mousedown", (event) => {
        event.preventDefault();
        startMotion(action, button);
      });
      button.addEventListener("touchstart", (event) => {
        event.preventDefault();
        startMotion(action, button);
      }, {passive: false});
    } else {
      button.addEventListener("click", () => sendControl(action));
    }
  });
  ["mouseup", "mouseleave", "touchend", "touchcancel"].forEach((eventName) => {
    window.addEventListener(eventName, () => {
      if (activeMotion) stopMotion(true);
    });
  });
  window.addEventListener("blur", () => {
    if (activeMotion) stopMotion(true);
  });
}

function bindViewModeControls() {
  document.querySelectorAll("[data-view-mode]").forEach((button) => {
    button.addEventListener("click", () => setViewMode(button.dataset.viewMode));
  });
}

function bindDebugDrawer() {
  const drawer = $("debug-drawer");
  $("open-debug")?.addEventListener("click", () => {
    drawer?.classList.add("open");
    drawer?.setAttribute("aria-hidden", "false");
    if (lastDashboard) renderDebugConfig(lastDashboard.thermal_overlay || {});
    setDebugPanelOpen(true);
  });
  $("close-debug")?.addEventListener("click", () => {
    drawer?.classList.remove("open");
    drawer?.setAttribute("aria-hidden", "true");
    setDebugPanelOpen(false);
  });
  drawer?.addEventListener("click", (event) => {
    if (event.target === drawer) {
      drawer.classList.remove("open");
      drawer.setAttribute("aria-hidden", "true");
      setDebugPanelOpen(false);
    }
  });

  ["cfg-dx", "cfg-dy", "cfg-scale", "cfg-alpha", "cfg-threshold"].forEach((id) => {
    $(id)?.addEventListener("input", () => {
      renderDebugConfig(readDebugConfig());
      schedulePreview();
    });
  });
  ["cfg-crosshair", "cfg-debug-boxes"].forEach((id) => {
    $(id)?.addEventListener("change", schedulePreview);
  });
  $("apply-debug")?.addEventListener("click", () => applyThermalConfig({persist: false}));
  $("save-debug")?.addEventListener("click", () => applyThermalConfig({persist: true}));
  $("reset-debug")?.addEventListener("click", () => applyThermalConfig({persist: true, reset: true}));
}

bindControls();
bindViewModeControls();
bindDebugDrawer();
pollStatus();
pollDetections();
pollRecords();
pollEvents();
setInterval(pollStatus, 1000);
setInterval(pollDetections, 1500);
setInterval(pollRecords, 5000);
setInterval(pollEvents, 3000);
