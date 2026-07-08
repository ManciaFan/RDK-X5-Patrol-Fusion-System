"""Flask MJPEG 服务：提供实时画面、快照、状态 API 和调试页面。"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np

try:
    from flask import Flask, Response, jsonify, render_template, render_template_string, request, send_from_directory
except ModuleNotFoundError as exc:
    if exc.name != "flask":
        raise

    # 系统 Python 有 BPU 库但可能没有 Flask，复用 demo 现有 venv 的纯 Web 依赖。
    python_version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    local_venv_site = (
        Path(__file__).resolve().parent
        / ".venv"
        / "lib"
        / python_version
        / "site-packages"
    )
    if not local_venv_site.is_dir():
        raise RuntimeError(
            "Flask 未安装。请先执行：pip install -r requirements.txt"
        ) from exc
    sys.path.insert(0, str(local_venv_site))
    from flask import Flask, Response, jsonify, render_template, render_template_string, request, send_from_directory

from camera_capture import CameraCapture
from control_adapter import ControlAdapter
from direct_h264_streamer import DirectH264Streamer
from distance_estimator import VisionDistanceEstimator
from event_manager import AlarmEventManager
from lidar_camera_mapper import LidarCameraMapper
from lidar_reader import LidarReader
from local_recorder import LocalRecorder
from overlay_utils import draw_demo_overlay
from thermal_overlay import ThermalOverlayManager
from thermal_reader import ThermalReader
from yolo_detector import YOLODetector


BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "video_config.json"
DIRECT_H264_CONFIG_PATH = BASE_DIR / "direct_h264_config.json"
RECORD_CONFIG_PATH = BASE_DIR / "record_config.json"
THERMAL_OVERLAY_CONFIG_PATH = BASE_DIR / "thermal_overlay_config.json"
PERFORMANCE_CONFIG_PATH = BASE_DIR / "performance_config.json"
DUAL_LINK_DIR = BASE_DIR.parent / "dual_link_demo"
L610_AGENT_STATE_PATH = DUAL_LINK_DIR / "l610_state.json"
L610_LEGACY_AGENT_STATE_PATH = DUAL_LINK_DIR / "l610_agent_state.json"


def load_config() -> Dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as config_file:
        return json.load(config_file)


def load_performance_config() -> Dict[str, Any]:
    default_config: Dict[str, Any] = {
        "local_video": {
            "stream_width": 640,
            "stream_height": 360,
            "target_fps": 12,
            "jpeg_quality": 65,
        },
        "thermal_confirm": {
            "enabled": True,
            "interval_ms": 400,
            "roi_downsample_width": 80,
        },
        "dashboard": {
            "status_poll_interval_ms": 1000,
            "config_post_debounce_ms": 250,
        },
        "debug_overlay": {
            "draw_only_when_panel_open": True,
        },
    }
    if not PERFORMANCE_CONFIG_PATH.is_file():
        return default_config
    try:
        with PERFORMANCE_CONFIG_PATH.open("r", encoding="utf-8") as config_file:
            loaded = json.load(config_file)
    except (OSError, json.JSONDecodeError) as exc:
        print(
            f"[WARN] 性能配置读取失败，使用默认值：{PERFORMANCE_CONFIG_PATH}: {exc}",
            flush=True,
        )
        return default_config
    if not isinstance(loaded, dict):
        return default_config
    for section, values in loaded.items():
        if isinstance(values, dict) and isinstance(
            default_config.get(section), dict
        ):
            default_config[section].update(values)
        else:
            default_config[section] = values
    return default_config


def load_direct_h264_config() -> Dict[str, Any]:
    with DIRECT_H264_CONFIG_PATH.open(
        "r", encoding="utf-8"
    ) as config_file:
        config = json.load(config_file)
    if not isinstance(config, dict):
        raise RuntimeError("direct_h264_config.json 顶层必须是对象")
    return config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RDK X5 双链路本地 AP Dashboard 服务"
    )
    parser.add_argument(
        "--direct-rtmp",
        action="store_true",
        help="启用 final BGR frame → FFmpeg rawvideo → H.264 RTMP",
    )
    parser.add_argument(
        "--direct-profile",
        choices=("low_300k", "stable_400k", "ultra_low"),
        help="覆盖 direct_h264_config.json 的默认档位",
    )
    parser.add_argument(
        "--rtmp-url",
        help="覆盖 direct_h264_config.json 中的 RTMP 地址",
    )
    mjpeg_group = parser.add_mutually_exclusive_group()
    mjpeg_group.add_argument(
        "--disable-mjpeg",
        action="store_true",
        help="禁用仅供本地 AP 或调试使用的 /video_feed",
    )
    mjpeg_group.add_argument(
        "--enable-mjpeg",
        action="store_true",
        help="显式启用仅供本地 AP 或调试使用的 /video_feed（普通本地模式默认开启）",
    )
    return parser.parse_args()


CONFIG = load_config()
PERFORMANCE_CONFIG = load_performance_config()
LOCAL_VIDEO_CONFIG = PERFORMANCE_CONFIG.get("local_video", {})
THERMAL_CONFIRM_CONFIG = PERFORMANCE_CONFIG.get("thermal_confirm", {})
DEBUG_OVERLAY_CONFIG = PERFORMANCE_CONFIG.get("debug_overlay", {})
HOST = str(CONFIG.get("host", "0.0.0.0"))
PORT = int(CONFIG.get("port", 8080))
JPEG_QUALITY = max(
    1,
    min(
        100,
        int(LOCAL_VIDEO_CONFIG.get("jpeg_quality", CONFIG.get("jpeg_quality", 50))),
    ),
)
STREAM_FPS = max(
    1.0,
    float(LOCAL_VIDEO_CONFIG.get("target_fps", CONFIG.get("fps", 10))),
)
FRAME_GENERATE_FPS = max(
    1.0,
    float(
        LOCAL_VIDEO_CONFIG.get(
            "generate_fps",
            min(STREAM_FPS, float(CONFIG.get("fps", 10))),
        )
    ),
)
STREAM_WIDTH = max(
    1,
    int(LOCAL_VIDEO_CONFIG.get("stream_width", CONFIG.get("stream_width", 640))),
)
STREAM_HEIGHT = max(
    1,
    int(LOCAL_VIDEO_CONFIG.get("stream_height", CONFIG.get("stream_height", 360))),
)
THERMAL_CONFIRM_ENABLED = bool(THERMAL_CONFIRM_CONFIG.get("enabled", True))
THERMAL_CONFIRM_INTERVAL_SEC = max(
    0.05,
    float(THERMAL_CONFIRM_CONFIG.get("interval_ms", 400)) / 1000.0,
)
THERMAL_CONFIRM_ROI_DOWNSAMPLE_WIDTH = max(
    8,
    int(THERMAL_CONFIRM_CONFIG.get("roi_downsample_width", 80)),
)
DRAW_ALL_CLASSES_DEBUG = bool(CONFIG.get("draw_all_classes_debug", False))
MAX_DRAW_BOXES = max(0, int(CONFIG.get("max_draw_boxes", 5)))
DRAW_CONF_THRESHOLD = float(CONFIG.get("draw_conf_threshold", 0.35))
LIDAR_ENABLED = bool(CONFIG.get("enable_lidar_distance", False))
LIDAR_MATCH_WINDOW_DEG = max(
    0.1,
    float(CONFIG.get("lidar_match_window_deg", 6.0)),
)
DISTANCE_PRIORITY = [
    str(value).strip().lower()
    for value in CONFIG.get("distance_priority", ["lidar", "vision"])
]
NO_CACHE_HEADERS = {
    "Cache-Control": "no-cache, no-store, must-revalidate",
    "Pragma": "no-cache",
    "Expires": "0",
}

DASHBOARD_FALLBACK_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>RDK X5 本地控制台 - 简易模式</title>
  <style>
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #0b1020;
      color: #e5edf7;
    }
    main {
      max-width: 1120px;
      margin: 0 auto;
      padding: 18px;
    }
    .card {
      background: rgba(15, 23, 42, 0.92);
      border: 1px solid rgba(148, 163, 184, 0.25);
      border-radius: 14px;
      padding: 14px;
      margin: 12px 0;
    }
    img {
      width: 100%;
      max-height: 70vh;
      object-fit: contain;
      background: #000;
      border-radius: 12px;
    }
    button {
      margin: 6px;
      padding: 10px 14px;
      border: 0;
      border-radius: 10px;
      background: #2563eb;
      color: white;
      font-weight: 700;
    }
    button.danger { background: #dc2626; }
    pre {
      overflow: auto;
      white-space: pre-wrap;
      word-break: break-word;
      background: #020617;
      padding: 12px;
      border-radius: 10px;
    }
    .warn { color: #fbbf24; }
  </style>
</head>
<body>
  <main>
    <h1>RDK X5 本地控制台</h1>
    <p class="warn">当前使用首页 fallback 简易模式：dashboard.html 模板加载失败，但视频、状态和控制仍可用。</p>
    <p>模板错误：{{ error }}</p>

    <section class="card">
      <h2>实时视频</h2>
      <img id="live-video" src="/video_feed" alt="实时视频">
      <p><a href="/snapshot.jpg" style="color:#93c5fd">打开单帧 snapshot</a></p>
    </section>

    <section class="card">
      <h2>本地控制</h2>
      <button class="danger" onclick="sendControl('emergency_stop')">急停</button>
      <button onclick="sendControl('stop')">停止</button>
      <button onclick="sendControl('standby')">待机</button>
      <button onclick="sendControl('forward')">前进</button>
      <button onclick="sendControl('backward')">后退</button>
      <button onclick="sendControl('left')">左转</button>
      <button onclick="sendControl('right')">右转</button>
      <pre id="control-result">等待操作...</pre>
    </section>

    <section class="card">
      <h2>状态</h2>
      <button onclick="loadStatus()">刷新状态</button>
      <pre id="status">正在读取 /api/dashboard/status ...</pre>
    </section>
  </main>

  <script>
    const video = document.getElementById("live-video");
    video.onerror = () => {
      video.onerror = null;
      setInterval(() => {
        video.src = "/snapshot.jpg?t=" + Date.now();
      }, 500);
    };

    async function loadStatus() {
      const status = document.getElementById("status");
      try {
        const resp = await fetch("/api/dashboard/status", { cache: "no-store" });
        status.textContent = JSON.stringify(await resp.json(), null, 2);
      } catch (err) {
        status.textContent = "状态读取失败: " + err;
      }
    }

    async function sendControl(action) {
      const output = document.getElementById("control-result");
      try {
        const resp = await fetch("/api/local/control", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ action, source: "dashboard_fallback" })
        });
        output.textContent = JSON.stringify(await resp.json(), null, 2);
        loadStatus();
      } catch (err) {
        output.textContent = "控制请求失败: " + err;
      }
    }

    loadStatus();
  </script>
</body>
</html>"""

app = Flask(__name__)
camera = CameraCapture(CONFIG)
detector = YOLODetector(CONFIG)
distance_estimator = VisionDistanceEstimator(CONFIG)
lidar_reader = LidarReader(CONFIG)
lidar_camera_mapper = LidarCameraMapper(CONFIG)
thermal_reader = ThermalReader(CONFIG)
thermal_overlay = ThermalOverlayManager(
    CONFIG,
    THERMAL_OVERLAY_CONFIG_PATH,
    draw_debug_only_when_panel_open=bool(
        DEBUG_OVERLAY_CONFIG.get("draw_only_when_panel_open", True)
    ),
)
direct_streamer: Optional[DirectH264Streamer] = None
local_recorder = LocalRecorder(RECORD_CONFIG_PATH)
control_adapter = ControlAdapter(BASE_DIR)
event_manager = AlarmEventManager(
    BASE_DIR / "events",
    confidence_threshold=float(CONFIG.get("alarm_person_conf_threshold", 0.65)),
    cooldown_sec=float(CONFIG.get("alarm_cooldown_sec", 10.0)),
)
MJPEG_ENABLED = True
_direct_frame_stop_event = threading.Event()
_direct_frame_thread: Optional[threading.Thread] = None
_pipeline_log_lock = threading.Lock()
_last_pipeline_log = 0.0
_latest_detections_lock = threading.Lock()
_latest_enriched_detections: list[Dict[str, Any]] = []
_view_mode_lock = threading.Lock()
_view_mode = "fusion"
_latest_frame_condition = threading.Condition()
_latest_final_frame = None
_latest_jpeg: Optional[bytes] = None
_latest_frame_seq = 0
_latest_frame_time = 0.0
_latest_frame_error = ""
_local_video_stop_event = threading.Event()
_local_video_thread: Optional[threading.Thread] = None
_mjpeg_client_count = 0
_thermal_confirm_lock = threading.Lock()
_last_thermal_confirm_at = 0.0
_last_thermal_confirm_results: list[Dict[str, Any]] = []
_recorder_submit_lock = threading.Lock()
_last_recorder_submit_at = 0.0


PAGE_TEMPLATE = """
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>RDK X5 智巡图传调试页面</title>
  <style>
    body {
      max-width: 960px;
      margin: 0 auto;
      padding: 20px;
      color: #e8edf2;
      background: #15191d;
      font-family: Arial, "Microsoft YaHei", sans-serif;
    }
    h1 { font-size: 24px; }
    .video {
      width: 100%;
      max-width: {{ width }}px;
      background: #252b31;
      border: 1px solid #4a535c;
    }
    .status {
      margin-top: 16px;
      padding: 14px;
      line-height: 1.9;
      background: #20262b;
      border-radius: 6px;
    }
    .control {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 6px 12px;
      margin: 10px 0;
    }
    .control input { grid-column: 1 / 3; width: 100%; }
    button {
      padding: 8px 12px;
      border: 0;
      border-radius: 5px;
      background: #357a50;
      color: white;
      cursor: pointer;
    }
    code { color: #8ad3ff; overflow-wrap: anywhere; }
    .ok { color: #78dc78; }
    .error { color: #ff7878; }
  </style>
</head>
<body>
  <h1>RDK X5 智巡图传调试页面</h1>
  <h2>实时画面</h2>
  {% if mjpeg_enabled %}
  <img class="video" src="/video_feed" alt="实时 MJPEG 画面">
  {% else %}
  <p>本地 MJPEG 接口当前被启动参数禁用；它只服务本地 AP，不参与云端推流。</p>
  {% endif %}
  <div class="status">
    <div>摄像头状态：<strong id="camera-status">正在连接...</strong></div>
    <div>传输分辨率：<span id="resolution">{{ width }} × {{ height }}</span></div>
    <div>摄像头实际分辨率：<span id="actual-resolution">等待画面</span></div>
    <div>设备：<span id="active-device">等待摄像头</span></div>
    <div>FPS：<span id="fps">0.0</span></div>
    <div>YOLO 状态：<strong id="yolo-status">正在加载...</strong></div>
    <div>YOLO 推理 FPS：<span id="yolo-fps">0.0</span></div>
    <div>检测数量：<span id="yolo-count">0</span></div>
    <div>/video_feed 本地 AP：
      <code>{{ video_feed_url if mjpeg_enabled else "disabled" }}</code>
    </div>
    <div>/snapshot.jpg 地址：<a href="{{ snapshot_url }}" target="_blank"><code>{{ snapshot_url }}</code></a></div>
  </div>
  <div class="status">
    <h2>视觉估距状态</h2>
    <div>是否启用：<strong id="distance-enabled">--</strong></div>
    <div>拟合文件状态：<strong id="distance-calibrated">--</strong></div>
    <div>fit_a：<span id="distance-fit-a">0</span></div>
    <div>fit_b：<span id="distance-fit-b">0</span></div>
    <div>person_fit_a：<span id="distance-person-fit-a">0</span></div>
    <div>黑框标定平均误差：<span id="distance-mean-error">--</span></div>
    <div>黑框标定最大误差：<span id="distance-max-error">--</span></div>
    <div>样本数：<span id="distance-sample-count">0</span></div>

    <div class="control">
      <label for="person-height">假设人体高度（厘米）</label>
      <span id="person-height-value">{{ distance_status.assumed_person_height_cm }}</span>
      <input id="person-height" type="range" min="120" max="190" step="1"
             value="{{ distance_status.assumed_person_height_cm }}">
    </div>
    <div class="control">
      <label for="person-distance-scale">人体距离比例系数</label>
      <span id="person-distance-scale-value">{{ distance_status.person_distance_scale }}</span>
      <input id="person-distance-scale" type="range"
             min="0.5" max="1.5" step="0.01"
             value="{{ distance_status.person_distance_scale }}">
    </div>
    <div class="control">
      <label for="person-distance-offset">人体距离偏移（米）</label>
      <span id="person-distance-offset-value">{{ distance_status.person_distance_offset_m }}</span>
      <input id="person-distance-offset" type="range"
             min="-2.0" max="2.0" step="0.05"
             value="{{ distance_status.person_distance_offset_m }}">
    </div>
    <button id="reload-distance-fit">重新加载黑框拟合参数</button>
    <span id="distance-action-message"></span>
    <p>
      视觉估距仅作为雷达未匹配时的辅助显示。
    </p>
  </div>
  <div class="status">
    <h2>雷达融合状态</h2>
    <div>雷达状态：<strong id="lidar-status">--</strong></div>
    <div>/scan 是否收到：<span id="lidar-scan-received">--</span></div>
    <div>有效雷达点：<span id="lidar-points">0</span></div>
    <div>角度标定状态：<strong id="lidar-calibrated">--</strong></div>
    <div>角度映射 k：<span id="lidar-k">--</span></div>
    <div>角度映射 b：<span id="lidar-b">--</span></div>
    <div>平均角度误差：<span id="lidar-mean-error">--</span></div>
    <div>匹配窗口：±<span id="lidar-window">--</span>°</div>
    <div>距离优先级：<strong>Lidar &gt; Vision</strong></div>
    <button id="reload-lidar-calib">重新加载雷达-摄像头角度标定参数</button>
    <span id="lidar-action-message"></span>
    <p>
      5 米内目标优先使用雷达距离；雷达匹配失败或超出有效范围时，
      使用视觉估距 Vision~ 作为辅助显示。
    </p>
  </div>
  <div class="status">
    <h2>热成像融合状态</h2>
    <div>热成像 overlay：<strong id="thermal-overlay-enabled">--</strong></div>
    <div>Thermal 状态：<strong id="thermal-status">--</strong></div>
    <div>来源：<span id="thermal-source">--</span></div>
    <div>配准模式：<span id="thermal-mode">translation_only</span></div>
    <div>平移参数文件：<strong id="thermal-loaded">--</strong></div>
    <div>最后更新时间：<span id="thermal-age">--</span></div>
    <div class="control">
      <label for="thermal-dx">dx</label>
      <span id="thermal-dx-value">0</span>
      <input id="thermal-dx" type="range" min="-200" max="200" step="1" value="0">
    </div>
    <div class="control">
      <label for="thermal-dy">dy</label>
      <span id="thermal-dy-value">0</span>
      <input id="thermal-dy" type="range" min="-200" max="200" step="1" value="0">
    </div>
    <div class="control">
      <label for="thermal-alpha">alpha</label>
      <span id="thermal-alpha-value">0.35</span>
      <input id="thermal-alpha" type="range" min="0" max="1" step="0.05" value="0.35">
    </div>
    <button id="reload-thermal-translation">重新加载热成像平移参数</button>
    <button id="toggle-thermal-overlay">打开/关闭热成像 overlay</button>
    <span id="thermal-action-message"></span>
    <p>
      热成像 overlay 使用 translation_only 平移配准参数，仅用于图传融合预览；
      后续可进一步做热源区域与 YOLO 框重叠判断。
    </p>
  </div>
  <script>
    function updateDistancePanel(status) {
      const enabled = document.getElementById("distance-enabled");
      const calibrated = document.getElementById("distance-calibrated");
      enabled.textContent = status.enable_vision_distance ? "已启用" : "已关闭";
      enabled.className = status.enable_vision_distance ? "ok" : "";
      calibrated.textContent = status.calibrated ? "已加载" : "未加载";
      calibrated.className = status.calibrated ? "ok" : "error";
      document.getElementById("distance-fit-a").textContent =
        Number(status.fit_a).toFixed(6);
      document.getElementById("distance-fit-b").textContent =
        Number(status.fit_b).toFixed(6);
      document.getElementById("distance-person-fit-a").textContent =
        Number(status.person_fit_a).toFixed(6);
      document.getElementById("distance-mean-error").textContent =
        status.mean_abs_error === null
          ? "--"
          : Number(status.mean_abs_error).toFixed(3) + " m";
      document.getElementById("distance-max-error").textContent =
        status.max_abs_error === null
          ? "--"
          : Number(status.max_abs_error).toFixed(3) + " m";
      document.getElementById("distance-sample-count").textContent =
        status.sample_count;
    }

    function updateLidarPanel(status) {
      const state = document.getElementById("lidar-status");
      const lidarText = !status.lidar_enabled
        ? "OFF"
        : status.lidar_ok ? "OK" : "ERROR";
      state.textContent = lidarText;
      state.className = status.lidar_ok
        ? "ok"
        : status.lidar_enabled ? "error" : "";
      document.getElementById("lidar-scan-received").textContent =
        status.lidar_scan_received ? "是" : "否";
      document.getElementById("lidar-points").textContent =
        status.lidar_points;
      const calibrated = document.getElementById("lidar-calibrated");
      calibrated.textContent = status.lidar_camera_calibrated
        ? "已加载"
        : "未加载";
      calibrated.className = status.lidar_camera_calibrated
        ? "ok"
        : "error";
      document.getElementById("lidar-k").textContent =
        Number(status.lidar_camera_k).toFixed(6);
      document.getElementById("lidar-b").textContent =
        Number(status.lidar_camera_b).toFixed(6);
      document.getElementById("lidar-mean-error").textContent =
        status.lidar_camera_mean_error_deg === null
          ? "--"
          : Number(status.lidar_camera_mean_error_deg).toFixed(3) + "°";
      document.getElementById("lidar-window").textContent =
        Number(status.lidar_match_window_deg).toFixed(1);
    }

    let thermalUpdateTimer = null;
    function updateThermalPanel(status) {
      const source = status.thermal_source ?? status.source;
      const mode = status.thermal_mode ?? status.mode;
      const loadedFlag =
        status.thermal_translation_loaded ?? status.translation_loaded;
      const age =
        status.thermal_last_update_age_ms ?? status.last_update_age_ms;
      const dx = status.thermal_dx ?? status.dx;
      const dy = status.thermal_dy ?? status.dy;
      const alpha = status.thermal_alpha ?? status.alpha;
      const enabled = document.getElementById("thermal-overlay-enabled");
      enabled.textContent = status.thermal_overlay_enabled ? "ON" : "OFF";
      enabled.className = status.thermal_overlay_enabled ? "ok" : "";
      const thermalState = document.getElementById("thermal-status");
      thermalState.textContent = !status.thermal_overlay_enabled
        ? "OFF"
        : status.thermal_ok ? "OK" : "ERROR";
      thermalState.className = status.thermal_ok
        ? "ok"
        : status.thermal_overlay_enabled ? "error" : "";
      document.getElementById("thermal-source").textContent =
        source || "--";
      document.getElementById("thermal-mode").textContent =
        mode;
      const loaded = document.getElementById("thermal-loaded");
      loaded.textContent = loadedFlag
        ? "已加载"
        : "使用配置回退";
      loaded.className = loadedFlag
        ? "ok"
        : "error";
      document.getElementById("thermal-age").textContent =
        age === null
          ? "--"
          : Number(age).toFixed(0) + " ms";
      document.getElementById("thermal-dx").value = dx;
      document.getElementById("thermal-dy").value = dy;
      document.getElementById("thermal-alpha").value = alpha;
      document.getElementById("thermal-dx-value").textContent =
        dx;
      document.getElementById("thermal-dy-value").textContent =
        dy;
      document.getElementById("thermal-alpha-value").textContent =
        Number(alpha).toFixed(2);
    }

    async function updateThermalConfig() {
      const payload = {
        thermal_shift_dx: Number(
          document.getElementById("thermal-dx").value
        ),
        thermal_shift_dy: Number(
          document.getElementById("thermal-dy").value
        ),
        thermal_overlay_alpha: Number(
          document.getElementById("thermal-alpha").value
        )
      };
      const response = await fetch("/api/thermal/config", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(payload)
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error_message || "热成像参数更新失败");
      }
      updateThermalPanel(data);
    }

    for (const id of ["thermal-dx", "thermal-dy", "thermal-alpha"]) {
      document.getElementById(id).addEventListener("input", () => {
        document.getElementById(id + "-value").textContent =
          id === "thermal-alpha"
            ? Number(document.getElementById(id).value).toFixed(2)
            : document.getElementById(id).value;
        clearTimeout(thermalUpdateTimer);
        thermalUpdateTimer = setTimeout(async () => {
          try {
            await updateThermalConfig();
          } catch (error) {
            document.getElementById("thermal-action-message").textContent =
              error.message;
          }
        }, 60);
      });
    }

    function bindDistanceControl(id, key) {
      const input = document.getElementById(id);
      const value = document.getElementById(id + "-value");
      input.addEventListener("input", () => {
        value.textContent = input.value;
      });
      input.addEventListener("change", async () => {
        const message = document.getElementById("distance-action-message");
        try {
          const response = await fetch("/api/distance/config", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({[key]: Number(input.value)})
          });
          const data = await response.json();
          if (!response.ok || data.ok === false) {
            throw new Error(data.message || "参数更新失败");
          }
          updateDistancePanel(data);
          message.textContent = "参数已更新";
        } catch (error) {
          message.textContent = error.message;
        }
      });
    }

    bindDistanceControl("person-height", "assumed_person_height_cm");
    bindDistanceControl(
      "person-distance-scale",
      "person_distance_scale"
    );
    bindDistanceControl(
      "person-distance-offset",
      "person_distance_offset_m"
    );

    document.getElementById("reload-distance-fit").addEventListener(
      "click",
      async () => {
        const message = document.getElementById("distance-action-message");
        try {
          const response = await fetch(
            "/api/distance/reload_fit",
            {method: "POST"}
          );
          const data = await response.json();
          updateDistancePanel(data);
          message.textContent = data.calibrated
            ? "黑框拟合参数已重新加载"
            : data.message;
        } catch (error) {
          message.textContent = error.message;
        }
      }
    );

    document.getElementById("reload-lidar-calib").addEventListener(
      "click",
      async () => {
        const message = document.getElementById("lidar-action-message");
        try {
          const response = await fetch(
            "/api/lidar_camera/reload",
            {method: "POST"}
          );
          const data = await response.json();
          message.textContent = data.calibrated
            ? "角度标定参数已重新加载"
            : data.error_message;
          await updateStatus();
        } catch (error) {
          message.textContent = error.message;
        }
      }
    );

    document.getElementById("reload-thermal-translation").addEventListener(
      "click",
      async () => {
        const message = document.getElementById("thermal-action-message");
        try {
          const response = await fetch(
            "/api/thermal/reload_translation",
            {method: "POST"}
          );
          const data = await response.json();
          updateThermalPanel(data);
          message.textContent = (
            data.thermal_translation_loaded ?? data.translation_loaded
          )
            ? "热成像平移参数已重新加载"
            : "平移文件不可用，继续使用配置回退";
        } catch (error) {
          message.textContent = error.message;
        }
      }
    );

    document.getElementById("toggle-thermal-overlay").addEventListener(
      "click",
      async () => {
        const message = document.getElementById("thermal-action-message");
        try {
          const current = document.getElementById(
            "thermal-overlay-enabled"
          ).textContent === "ON";
          const response = await fetch("/api/thermal/enable", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({enable: !current})
          });
          const data = await response.json();
          updateThermalPanel(data);
          message.textContent = data.thermal_overlay_enabled
            ? "热成像 overlay 已打开"
            : "热成像 overlay 已关闭";
        } catch (error) {
          message.textContent = error.message;
        }
      }
    );

    async function updateStatus() {
      const statusElement = document.getElementById("camera-status");
      try {
        const response = await fetch("/api/status", {cache: "no-store"});
        const data = await response.json();
        statusElement.textContent = data.camera_opened ? "OK" : "ERROR";
        statusElement.className = data.camera_opened ? "ok" : "error";
        document.getElementById("resolution").textContent =
          data.stream_width + " × " + data.stream_height;
        document.getElementById("actual-resolution").textContent =
          data.actual_width && data.actual_height
            ? data.actual_width + " × " + data.actual_height
            : "等待画面";
        document.getElementById("active-device").textContent =
          data.active_device || "未打开";
        document.getElementById("fps").textContent =
          Number(data.fps).toFixed(1);
        const yoloElement = document.getElementById("yolo-status");
        yoloElement.textContent =
          !data.yolo_enabled ? "OFF" : data.yolo_ok ? "OK" : "ERROR";
        yoloElement.className =
          data.yolo_enabled && data.yolo_ok ? "ok" :
          data.yolo_enabled ? "error" : "";
        document.getElementById("yolo-fps").textContent =
          Number(data.yolo_infer_fps).toFixed(1);
        document.getElementById("yolo-count").textContent =
          data.yolo_last_count;
        updateDistancePanel(data.vision_distance);
        updateLidarPanel(data);
        updateThermalPanel(data);
      } catch (error) {
        statusElement.textContent = "状态接口不可用";
        statusElement.className = "error";
      }
    }
    updateStatus();
    setInterval(updateStatus, 1000);
  </script>
</body>
</html>
"""


def _placeholder_frame(status: Dict[str, Any]):
    width = STREAM_WIDTH
    height = STREAM_HEIGHT
    frame = np.full((height, width, 3), 35, dtype=np.uint8)

    message = str(
        status.get("error_message")
        or status.get("message", "camera frame unavailable")
    )
    cv2.putText(
        frame,
        "NO CAMERA FRAME",
        (max(20, width // 2 - 145), height // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (80, 80, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        message[:70],
        (20, min(height - 25, height // 2 + 42)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (210, 210, 210),
        1,
        cv2.LINE_AA,
    )
    return frame


def _maybe_log_pipeline_status(
    camera_status: Dict[str, Any],
    yolo_status: Dict[str, Any],
    drawn_boxes: int,
) -> None:
    """有视频请求时每三秒输出一次采集、推理和画框状态。"""
    global _last_pipeline_log

    now = time.monotonic()
    if now - _last_pipeline_log < 3.0:
        return
    if not _pipeline_log_lock.acquire(blocking=False):
        return
    try:
        if now - _last_pipeline_log < 3.0:
            return
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(
            f"[{timestamp}] [Pipeline] "
            f"camera_fps={float(camera_status.get('fps', 0.0)):.1f}, "
            f"yolo_fps={float(yolo_status.get('infer_fps', 0.0)):.1f}, "
            f"detections={int(yolo_status.get('last_count', 0))}, "
            f"drawn_boxes={drawn_boxes}",
            flush=True,
        )
        _last_pipeline_log = now
    finally:
        _pipeline_log_lock.release()


def _enrich_detections(
    detections: list[Dict[str, Any]],
    fallback_source_width: int = 0,
) -> list[Dict[str, Any]]:
    """先算 Vision，再用当前雷达扫描非阻塞覆盖有效 person 距离。"""
    enriched = []
    for detection in detections:
        item = dict(detection)
        if str(item.get("class_name", "")).strip().lower() == "person":
            try:
                item = distance_estimator.enrich_detection(item)
            except Exception as exc:
                bbox = item.get("bbox", [0, 0, 0, 0])
                bbox_height = (
                    max(0, int(bbox[3]) - int(bbox[1]))
                    if isinstance(bbox, (list, tuple)) and len(bbox) == 4
                    else 0
                )
                item.update(
                    {
                        "bbox_height_px": bbox_height,
                        "vision_distance_m": None,
                        "distance_m": None,
                        "distance_source": "vision",
                        "distance_label": "Dist:N/A",
                        "distance_valid": False,
                        "distance_calibrated": False,
                        "distance_message": f"distance error: {exc}",
                    }
                )
            try:
                item = _apply_lidar_distance(item, fallback_source_width)
            except Exception as exc:
                # 雷达链路的任何异常都不能破坏视觉距离或 YOLO 框。
                item["lidar_matched"] = False
                item["lidar_message"] = f"lidar match error: {exc}"
        enriched.append(item)
    return enriched


def _lidar_has_priority() -> bool:
    try:
        return DISTANCE_PRIORITY.index("lidar") < DISTANCE_PRIORITY.index(
            "vision"
        )
    except ValueError:
        return bool(DISTANCE_PRIORITY and DISTANCE_PRIORITY[0] == "lidar")


def _apply_lidar_distance(
    detection: Dict[str, Any],
    fallback_source_width: int = 0,
) -> Dict[str, Any]:
    """根据 person 框中心预测角度，并用最近一帧 /scan 查询距离。"""
    item = dict(detection)
    if not LIDAR_ENABLED:
        return item

    item.update(
        {
            "image_x_ratio": None,
            "predicted_lidar_angle_deg": None,
            "lidar_angle_deg": None,
            "lidar_matched": False,
            "lidar_distance_m": None,
            "matched_lidar_angle_deg": None,
            "lidar_point_count": 0,
            "lidar_message": "",
        }
    )
    bbox = item.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        item["lidar_message"] = "invalid bbox"
        return item
    try:
        source_width = int(item.get("source_width") or fallback_source_width)
        center_x = (float(bbox[0]) + float(bbox[2])) / 2.0
    except (TypeError, ValueError):
        item["lidar_message"] = "invalid bbox coordinates"
        return item
    if source_width <= 0:
        item["lidar_message"] = "invalid source width"
        return item

    image_x_ratio = max(0.0, min(1.0, center_x / source_width))
    item["image_x_ratio"] = round(image_x_ratio, 6)
    predicted_angle = lidar_camera_mapper.predict_angle(image_x_ratio)
    item["predicted_lidar_angle_deg"] = predicted_angle
    item["lidar_angle_deg"] = predicted_angle
    if predicted_angle is None:
        item["lidar_message"] = "lidar camera calibration unavailable"
        return item

    match = lidar_reader.query_distance_by_angle(
        predicted_angle,
        LIDAR_MATCH_WINDOW_DEG,
    )
    item["lidar_matched"] = bool(match.get("matched"))
    item["lidar_message"] = str(match.get("message", ""))
    item["lidar_point_count"] = int(match.get("point_count", 0) or 0)
    item["matched_lidar_angle_deg"] = match.get("matched_angle_deg")
    if not match.get("matched"):
        return item

    distance = float(match["distance_m"])
    item["lidar_distance_m"] = round(distance, 3)
    vision_is_valid = bool(
        item.get("distance_valid")
        and item.get("distance_source") == "vision"
    )
    if _lidar_has_priority() or not vision_is_valid:
        item.update(
            {
                "distance_m": round(distance, 3),
                "distance_source": "lidar",
                "distance_label": f"Lidar {distance:.1f}m",
                "distance_valid": True,
                "distance_calibrated": True,
                "distance_message": "",
            }
        )
    return item


def _get_view_mode() -> str:
    with _view_mode_lock:
        return _view_mode


def _set_view_mode(mode: str) -> str:
    normalized = str(mode or "").strip().lower()
    if normalized not in {"visible", "thermal", "fusion"}:
        raise ValueError("mode must be visible, thermal or fusion")
    global _view_mode
    with _view_mode_lock:
        _view_mode = normalized
    return normalized


def _view_mode_label(mode: str) -> str:
    return {
        "visible": "可见光",
        "thermal": "热成像",
        "fusion": "融合画面",
    }.get(mode, "融合画面")


def _view_mode_hint(mode: str) -> str:
    return {
        "visible": "当前仅显示可见光画面",
        "thermal": "当前仅显示热成像画面",
        "fusion": "当前显示红外/可见光融合画面",
    }.get(mode, "当前显示红外/可见光融合画面")


def _thermal_placeholder_frame(message: str = "THERMAL OFFLINE"):
    frame = np.zeros((STREAM_HEIGHT, STREAM_WIDTH, 3), dtype=np.uint8)
    cv2.putText(
        frame,
        message,
        (32, STREAM_HEIGHT // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 140, 255),
        2,
        cv2.LINE_AA,
    )
    return frame


def _apply_thermal_confirmation(
    detections: list[Dict[str, Any]],
    thermal_frame,
    source_size: Optional[tuple[int, int]],
    mapped_thermal_frame=None,
) -> list[Dict[str, Any]]:
    global _last_thermal_confirm_at, _last_thermal_confirm_results
    enriched = []
    person_count = sum(
        1
        for detection in detections
        if str(detection.get("class_name", "")).strip().lower() == "person"
    )
    now = time.monotonic()
    if (
        THERMAL_CONFIRM_ENABLED
        and thermal_frame is not None
        and person_count > 0
    ):
        with _thermal_confirm_lock:
            cache_valid = (
                _last_thermal_confirm_results
                and len(_last_thermal_confirm_results) >= person_count
                and now - _last_thermal_confirm_at
                < THERMAL_CONFIRM_INTERVAL_SEC
            )
            cached_results = [
                dict(item) for item in _last_thermal_confirm_results
            ] if cache_valid else []
    else:
        cache_valid = False
        cached_results = []

    computed_results: list[Dict[str, Any]] = []
    person_index = 0
    for detection in detections:
        item = dict(detection)
        if str(item.get("class_name", "")).strip().lower() != "person":
            item.update(
                {
                    "thermal_person_confirmed": False,
                    "thermal_person_score": 0.0,
                    "thermal_status_text": "NO",
                }
            )
            enriched.append(item)
            continue

        if not THERMAL_CONFIRM_ENABLED:
            thermal_status = {
                "thermal_person_confirmed": False,
                "thermal_person_score": 0.0,
                "thermal_status_text": "NO",
            }
        elif thermal_frame is None:
            thermal_status = {
                "thermal_person_confirmed": False,
                "thermal_person_score": 0.0,
                "thermal_status_text": "OFFLINE",
            }
        elif cache_valid:
            thermal_status = dict(cached_results[person_index])
        else:
            thermal_status = thermal_overlay.analyze_person_detection(
                item,
                thermal_frame,
                STREAM_WIDTH,
                STREAM_HEIGHT,
                source_size,
                mapped_thermal_frame=mapped_thermal_frame,
                roi_downsample_width=THERMAL_CONFIRM_ROI_DOWNSAMPLE_WIDTH,
            )
            computed_results.append(dict(thermal_status))
        person_index += 1
        item.update(thermal_status)
        enriched.append(item)
    if computed_results:
        with _thermal_confirm_lock:
            _last_thermal_confirm_at = now
            _last_thermal_confirm_results = computed_results
    return enriched


def _current_frame():
    camera_status = camera.get_status()
    frame = camera.get_frame()
    has_camera_frame = frame is not None
    detections = []
    source_size = None
    thermal_reader_status = thermal_reader.get_status()
    thermal_frame = (
        thermal_reader.get_frame()
        if thermal_reader_status["thermal_ok"]
        else None
    )

    if not has_camera_frame:
        frame = _placeholder_frame(camera_status)
        with _latest_detections_lock:
            _latest_enriched_detections.clear()
    else:
        source_height, source_width = frame.shape[:2]
        source_size = (source_width, source_height)
        detector.submit_frame(frame)
        detections = _enrich_detections(
            detector.get_detections(),
            fallback_source_width=source_width,
        )
        view_mode = _get_view_mode()
        mapped_thermal_frame = None
        if thermal_frame is not None and view_mode in ("thermal", "fusion"):
            mapped_thermal_frame = thermal_overlay.apply_translation(
                thermal_frame,
                STREAM_WIDTH,
                STREAM_HEIGHT,
            )
        detections = _apply_thermal_confirmation(
            detections,
            thermal_frame,
            source_size,
            mapped_thermal_frame=mapped_thermal_frame,
        )
        with _latest_detections_lock:
            _latest_enriched_detections.clear()
            _latest_enriched_detections.extend(dict(item) for item in detections)
        frame = cv2.resize(
            frame,
            (STREAM_WIDTH, STREAM_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )
        if view_mode == "thermal" and thermal_frame is None:
            frame = _thermal_placeholder_frame()
        else:
            frame = thermal_overlay.render_display(
                view_mode,
                frame,
                thermal_frame,
                mapped_thermal_frame=mapped_thermal_frame,
            )

    yolo_status = detector.get_status()
    distance_status = distance_estimator.get_status()
    lidar_status = lidar_reader.get_status()
    thermal_overlay_status = thermal_overlay.get_status()
    overlay_status = {
        **camera_status,
        "show_timestamp": bool(CONFIG.get("show_timestamp", True)),
        "yolo_enabled": yolo_status["enabled"],
        "yolo_ok": yolo_status["ok"],
        "yolo_infer_fps": yolo_status["infer_fps"],
        "yolo_last_count": yolo_status["last_count"],
        "draw_yolo_boxes": (
            bool(CONFIG.get("draw_yolo_boxes", True))
            and has_camera_frame
        ),
        "draw_all_classes_debug": DRAW_ALL_CLASSES_DEBUG,
        "max_draw_boxes": MAX_DRAW_BOXES,
        "draw_conf_threshold": DRAW_CONF_THRESHOLD,
        "yolo_target_classes": CONFIG.get(
            "yolo_target_classes",
            ["person"],
        ),
        "enable_vision_distance": distance_status[
            "enable_vision_distance"
        ],
        "distance_calibrated": distance_status["calibrated"],
        "lidar_enabled": LIDAR_ENABLED,
        "lidar_ok": lidar_status["ok"],
        "show_lidar_angle_debug": bool(
            CONFIG.get("show_lidar_angle_debug", False)
        ),
        "view_mode": _get_view_mode(),
        "show_thermal_debug_boxes": bool(
            thermal_overlay_status.get("show_debug_boxes")
            and (
                not thermal_overlay_status.get(
                    "draw_debug_only_when_panel_open"
                )
                or thermal_overlay_status.get("debug_panel_open")
            )
        ),
        "thermal_overlay_enabled": thermal_overlay_status[
            "enable_thermal_overlay"
        ],
        "thermal_ok": thermal_reader_status["thermal_ok"],
    }
    final_frame = draw_demo_overlay(
        frame,
        overlay_status,
        detections=detections,
        source_size=source_size,
    )
    _submit_recorder_frame_throttled(final_frame)
    event_manager.maybe_record_person(detections, final_frame)
    _maybe_log_pipeline_status(
        camera_status,
        yolo_status,
        int(overlay_status.get("_drawn_boxes_count", 0)),
    )
    return final_frame


def _submit_recorder_frame_throttled(frame) -> None:
    global _last_recorder_submit_at
    if frame is None or not local_recorder.enabled:
        return
    recorder_fps = max(1.0, float(getattr(local_recorder, "fps", 5.0)))
    now = time.monotonic()
    with _recorder_submit_lock:
        if now - _last_recorder_submit_at < (1.0 / recorder_fps):
            return
        _last_recorder_submit_at = now
    local_recorder.submit_frame(frame)


def _direct_frame_loop() -> None:
    """独立生成最终融合帧；不经过 JPEG、HTTP、MJPEG 或 snapshot。"""
    if direct_streamer is None:
        return
    frame_interval = 1.0 / direct_streamer.target_fps
    next_frame_at = time.monotonic()
    while not _direct_frame_stop_event.is_set():
        try:
            final_frame = _current_frame()
            direct_streamer.submit_frame(final_frame)
        except Exception as exc:
            print(
                f"[DirectH264] 生成或提交 final BGR frame 失败：{exc}",
                flush=True,
            )
        next_frame_at += frame_interval
        remaining = next_frame_at - time.monotonic()
        if remaining > 0:
            _direct_frame_stop_event.wait(
                min(remaining, frame_interval)
            )
        else:
            next_frame_at = time.monotonic()


def _start_direct_frame_loop() -> None:
    global _direct_frame_thread
    if direct_streamer is None or not direct_streamer.enabled:
        return
    if _direct_frame_thread and _direct_frame_thread.is_alive():
        return
    _direct_frame_stop_event.clear()
    _direct_frame_thread = threading.Thread(
        target=_direct_frame_loop,
        name="direct-h264-final-frame",
        daemon=True,
    )
    _direct_frame_thread.start()


def _stop_direct_frame_loop() -> None:
    global _direct_frame_thread
    _direct_frame_stop_event.set()
    thread = _direct_frame_thread
    if thread and thread.is_alive():
        thread.join(timeout=3.0)
    _direct_frame_thread = None


def _encode_current_frame() -> bytes:
    with _latest_frame_condition:
        cache_age = time.monotonic() - _latest_frame_time
        if _latest_jpeg is not None and cache_age <= max(1.0, 2.0 / STREAM_FPS):
            return bytes(_latest_jpeg)
    frame = _current_frame()
    ok, encoded = cv2.imencode(
        ".jpg",
        frame,
        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
    )
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return encoded.tobytes()


def _publish_latest_frame(frame, jpeg: bytes, error: str = "") -> None:
    global _latest_final_frame, _latest_jpeg, _latest_frame_seq
    global _latest_frame_time, _latest_frame_error
    with _latest_frame_condition:
        _latest_final_frame = frame
        _latest_jpeg = bytes(jpeg)
        _latest_frame_seq += 1
        _latest_frame_time = time.monotonic()
        _latest_frame_error = str(error or "")
        _latest_frame_condition.notify_all()


def _get_latest_jpeg_after(last_seq: int, timeout: float) -> tuple[int, Optional[bytes]]:
    deadline = time.monotonic() + max(0.01, timeout)
    with _latest_frame_condition:
        while (
            _latest_frame_seq <= last_seq
            and not _local_video_stop_event.is_set()
        ):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            _latest_frame_condition.wait(timeout=remaining)
        if _latest_jpeg is None:
            return last_seq, None
        return _latest_frame_seq, bytes(_latest_jpeg)


def _get_latest_jpeg(timeout: float) -> Optional[bytes]:
    deadline = time.monotonic() + max(0.01, timeout)
    with _latest_frame_condition:
        while _latest_jpeg is None and not _local_video_stop_event.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            _latest_frame_condition.wait(timeout=remaining)
        if _latest_jpeg is None:
            return None
        return bytes(_latest_jpeg)


def _register_mjpeg_client() -> None:
    global _mjpeg_client_count
    with _latest_frame_condition:
        _mjpeg_client_count += 1
        _latest_frame_condition.notify_all()


def _unregister_mjpeg_client() -> None:
    global _mjpeg_client_count
    with _latest_frame_condition:
        _mjpeg_client_count = max(0, _mjpeg_client_count - 1)
        _latest_frame_condition.notify_all()


def _local_video_frame_loop() -> None:
    global _latest_frame_error
    frame_interval = 1.0 / FRAME_GENERATE_FPS
    next_frame_at = time.monotonic()
    while not _local_video_stop_event.is_set():
        with _latest_frame_condition:
            has_clients = _mjpeg_client_count > 0
        if not has_clients:
            _local_video_stop_event.wait(0.1)
            next_frame_at = time.monotonic()
            continue
        try:
            frame = _current_frame()
            ok, encoded = cv2.imencode(
                ".jpg",
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
            )
            if not ok:
                raise RuntimeError("JPEG encoding failed")
            _publish_latest_frame(frame, encoded.tobytes())
        except Exception as exc:
            with _latest_frame_condition:
                _latest_frame_error = str(exc)
                _latest_frame_condition.notify_all()
            print(f"[MJPEG] 后台生成视频帧失败：{exc}", flush=True)

        next_frame_at += frame_interval
        remaining = next_frame_at - time.monotonic()
        if remaining > 0:
            _local_video_stop_event.wait(min(remaining, frame_interval))
        else:
            next_frame_at = time.monotonic()


def _start_local_video_frame_loop() -> None:
    global _local_video_thread
    if _local_video_thread and _local_video_thread.is_alive():
        return
    _local_video_stop_event.clear()
    _local_video_thread = threading.Thread(
        target=_local_video_frame_loop,
        name="local-ap-final-frame",
        daemon=True,
    )
    _local_video_thread.start()


def _stop_local_video_frame_loop() -> None:
    global _local_video_thread
    _local_video_stop_event.set()
    with _latest_frame_condition:
        _latest_frame_condition.notify_all()
    thread = _local_video_thread
    if thread and thread.is_alive():
        thread.join(timeout=3.0)
    _local_video_thread = None


def _mjpeg_stream():
    _register_mjpeg_client()
    frame_interval = 1.0 / STREAM_FPS
    next_frame_at = time.monotonic()
    try:
        while True:
            jpeg = _get_latest_jpeg(timeout=max(1.0, 2.0 / STREAM_FPS))
            if jpeg is None:
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                + jpeg
                + b"\r\n"
            )
            next_frame_at += frame_interval
            remaining = next_frame_at - time.monotonic()
            if remaining > 0:
                time.sleep(min(remaining, frame_interval))
            else:
                next_frame_at = time.monotonic()
    except (GeneratorExit, BrokenPipeError, ConnectionResetError):
        return
    finally:
        _unregister_mjpeg_client()


def _lidar_api_status() -> Dict[str, Any]:
    reader_status = lidar_reader.get_status()
    return {
        "ok": bool(not LIDAR_ENABLED or reader_status["ok"]),
        "lidar_enabled": LIDAR_ENABLED,
        "lidar_ok": reader_status["ok"],
        "scan_topic": reader_status["scan_topic"],
        "scan_received": reader_status["scan_received"],
        "valid_points": reader_status["valid_points"],
        "last_update_age_ms": reader_status["last_update_age_ms"],
        "valid_min_m": reader_status["valid_min_m"],
        "valid_max_m": reader_status["valid_max_m"],
        "match_window_deg": LIDAR_MATCH_WINDOW_DEG,
        "cluster_gap_m": reader_status["cluster_gap_m"],
        "min_points": reader_status["min_points"],
        "message": reader_status["message"],
        "error_message": reader_status["error_message"],
    }


def _thermal_api_status() -> Dict[str, Any]:
    reader_status = thermal_reader.get_status()
    overlay_status = thermal_overlay.get_status()
    enabled = overlay_status["enable_thermal_overlay"]
    errors = [
        message
        for message in (
            reader_status.get("error_message"),
            overlay_status.get("error_message"),
        )
        if message
    ]
    return {
        "ok": bool(not enabled or reader_status["thermal_ok"]),
        "thermal_overlay_enabled": enabled,
        "thermal_ok": reader_status["thermal_ok"],
        "capture_mode": reader_status["capture_mode"],
        "source": reader_status["source"],
        "width": reader_status["width"],
        "height": reader_status["height"],
        "last_update_age_ms": reader_status["last_update_age_ms"],
        "translation_loaded": overlay_status["translation_loaded"],
        "mode": overlay_status["mode"],
        "dx": overlay_status["dx"],
        "dy": overlay_status["dy"],
        "scale": overlay_status["scale"],
        "alpha": overlay_status["alpha"],
        "show_crosshair": overlay_status["show_crosshair"],
        "show_debug_boxes": overlay_status["show_debug_boxes"],
        "thermal_confirm_threshold": overlay_status[
            "thermal_confirm_threshold"
        ],
        "runtime_config_path": overlay_status["runtime_config_path"],
        "runtime_config_loaded": overlay_status["runtime_config_loaded"],
        "translation_path": overlay_status["translation_path"],
        "error_message": "; ".join(errors),
    }


def _direct_h264_api_status() -> Dict[str, Any]:
    if direct_streamer is not None:
        return direct_streamer.get_stats()
    return {
        "enabled": False,
        "profile": "",
        "rtmp_url": "",
        "http_flv_url": "",
        "target_width": 0,
        "target_height": 0,
        "target_fps": 0.0,
        "bitrate_kbps": 0,
        "gop": 0,
        "submitted_frames": 0,
        "sent_frames": 0,
        "dropped_frames": 0,
        "ffmpeg_restarts": 0,
        "ffmpeg_alive": False,
        "actual_send_fps": 0.0,
        "stdin_write_fail_count": 0,
        "last_error": "",
    }


def _latest_detections_snapshot() -> list[Dict[str, Any]]:
    with _latest_detections_lock:
        if _latest_enriched_detections:
            return [dict(item) for item in _latest_enriched_detections]
    detections = _enrich_detections(detector.get_detections())
    thermal_reader_status = thermal_reader.get_status()
    thermal_frame = (
        thermal_reader.get_frame()
        if thermal_reader_status["thermal_ok"]
        else None
    )
    camera_frame = camera.get_frame()
    source_size = None
    if camera_frame is not None:
        height, width = camera_frame.shape[:2]
        source_size = (width, height)
    return _apply_thermal_confirmation(detections, thermal_frame, source_size)


def _nearest_target(
    detections: list[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    persons = [
        item
        for item in detections
        if str(item.get("class_name", "")).strip().lower() == "person"
    ]
    if not persons:
        return None

    def sort_key(item: Dict[str, Any]) -> tuple[int, float]:
        distance = item.get("distance_m")
        try:
            return (0, float(distance))
        except (TypeError, ValueError):
            return (1, -float(item.get("confidence", 0.0) or 0.0))

    target = sorted(persons, key=sort_key)[0]
    distance = target.get("distance_m")
    try:
        distance = round(float(distance), 3)
    except (TypeError, ValueError):
        distance = None
    return {
        "class_name": str(target.get("class_name", "person")),
        "confidence": round(float(target.get("confidence", 0.0) or 0.0), 3),
        "distance_m": distance,
        "thermal_status_text": str(target.get("thermal_status_text") or "NO"),
        "thermal_person_confirmed": bool(
            target.get("thermal_person_confirmed")
        ),
        "thermal_person_score": float(
            target.get("thermal_person_score", 0.0) or 0.0
        ),
        "thermal_region_mean": target.get("thermal_region_mean"),
        "thermal_region_threshold": target.get("thermal_region_threshold"),
    }


def _read_l610_agent_state() -> Dict[str, Any]:
    default_state: Dict[str, Any] = {
        "device_id": "rdk_x5_car_001",
        "agent_running": False,
        "running": False,
        "cloud_connected": False,
        "l610_cloud_connected": False,
        "last_heartbeat_at": "",
        "last_status_upload_at": "",
        "last_command_at": "",
        "last_snapshot_upload_at": "",
        "last_alarm_at": "",
        "upload_fail_count": 0,
        "command_fail_count": 0,
        "cloud_base_url": "",
        "cloud_mode": "",
        "command_backend": "unknown",
        "network_interface": "",
        "network": {},
        "last_error": "",
        "updated_at": "",
        # 兼容旧前端字段。
        "consecutive_failures": 0,
        "network_mode": "unknown",
        "remote_supervision": False,
        "last_status_at": "",
        "last_snapshot_at": "",
    }
    state_path = L610_AGENT_STATE_PATH
    if not state_path.is_file() and L610_LEGACY_AGENT_STATE_PATH.is_file():
        state_path = L610_LEGACY_AGENT_STATE_PATH
    if not state_path.is_file():
        return default_state
    try:
        with state_path.open("r", encoding="utf-8") as file_obj:
            state = json.load(file_obj)
    except (OSError, json.JSONDecodeError):
        return default_state
    if not isinstance(state, dict):
        return default_state
    default_state.update(state)

    network = default_state.get("network")
    if not isinstance(network, dict):
        network = {}
        default_state["network"] = network

    default_state["agent_running"] = bool(
        default_state.get("agent_running", default_state.get("running", False))
    )
    default_state["running"] = bool(default_state.get("agent_running"))
    default_state["last_status_upload_at"] = str(
        default_state.get("last_status_upload_at")
        or default_state.get("last_status_at")
        or ""
    )
    default_state["last_status_at"] = default_state["last_status_upload_at"]
    default_state["last_snapshot_upload_at"] = str(
        default_state.get("last_snapshot_upload_at")
        or default_state.get("last_snapshot_at")
        or ""
    )
    default_state["last_snapshot_at"] = default_state["last_snapshot_upload_at"]
    default_state["upload_fail_count"] = int(
        default_state.get("upload_fail_count")
        or default_state.get("consecutive_failures")
        or 0
    )
    default_state["consecutive_failures"] = default_state["upload_fail_count"]
    default_state["command_fail_count"] = int(
        default_state.get("command_fail_count") or 0
    )
    default_state["cloud_mode"] = str(default_state.get("cloud_mode") or "")
    default_state["command_backend"] = str(
        default_state.get("command_backend") or "unknown"
    )
    default_state["network_interface"] = str(
        default_state.get("network_interface")
        or network.get("candidate_l610_interface")
        or network.get("default_interface")
        or ""
    )
    if default_state["network_interface"]:
        default_state["network_mode"] = default_state["network_interface"]
    return default_state


def _iso_age_sec(value: str) -> Optional[float]:
    if not value:
        return None
    try:
        timestamp = datetime.fromisoformat(value)
        now = datetime.now(timestamp.tzinfo)
        return max(0.0, (now - timestamp).total_seconds())
    except (TypeError, ValueError):
        return None


def _dashboard_status_payload() -> Dict[str, Any]:
    camera_status = camera.get_status()
    yolo_status = detector.get_status()
    lidar_status = lidar_reader.get_status()
    thermal_status = _thermal_api_status()
    recorder_status = local_recorder.get_status()
    control_status = control_adapter.get_status()
    event_status = event_manager.get_status()
    l610_state = _read_l610_agent_state()
    l610_age = _iso_age_sec(str(l610_state.get("updated_at") or ""))
    detections = _latest_detections_snapshot()
    person_count = sum(
        1
        for item in detections
        if str(item.get("class_name", "")).strip().lower() == "person"
    )
    nearest_target = _nearest_target(detections)
    thermal_status_text = (
        str(nearest_target.get("thermal_status_text"))
        if nearest_target
        else "OFFLINE"
        if not thermal_status.get("thermal_ok")
        else "NO"
    )
    view_mode = _get_view_mode()
    overlay_config = thermal_overlay.get_config()

    return {
        "ok": True,
        "mode": control_status.get("mode", "manual"),
        "view_mode": view_mode,
        "view_mode_label": _view_mode_label(view_mode),
        "view_mode_hint": _view_mode_hint(view_mode),
        "camera_ok": bool(camera_status.get("camera_opened")),
        "yolo_ok": bool(yolo_status.get("ok")),
        "yolo_fps": float(yolo_status.get("infer_fps", 0.0) or 0.0),
        "display_fps": float(camera_status.get("fps", 0.0) or 0.0),
        "stream_width": STREAM_WIDTH,
        "stream_height": STREAM_HEIGHT,
        "person_count": person_count,
        "nearest_target": nearest_target,
        "lidar_ok": bool(lidar_status.get("ok")),
        "thermal_ok": bool(thermal_status.get("thermal_ok")),
        "thermal_confirmed": bool(
            nearest_target and nearest_target.get("thermal_person_confirmed")
        ),
        "thermal_status_text": thermal_status_text,
        "thermal_person_score": float(
            nearest_target.get("thermal_person_score", 0.0)
            if nearest_target
            else 0.0
        ),
        "thermal_overlay": overlay_config,
        "thermal_overlay_status": thermal_status,
        "l610_online": bool(
            l610_state.get("agent_running")
            and l610_age is not None
            and l610_age < 15.0
        ),
        "l610": l610_state,
        "recording": bool(recorder_status.get("recording")),
        "storage": {
            "path": recorder_status.get("path", ""),
            "free_gb": recorder_status.get("free_gb", 0.0),
            "retention_hours": recorder_status.get("retention_hours", 24),
            "storage_type": recorder_status.get("storage_type", "unknown"),
        },
        "last_alarm": event_status.get("last_alarm"),
        "control": control_status,
        "recorder": recorder_status,
    }


@app.get("/")
def index():
    try:
        return render_template("dashboard.html")
    except Exception as exc:
        print(
            f"[WARN] dashboard.html 模板加载失败，返回首页 fallback: {exc}",
            flush=True,
        )
        response = render_template_string(
            DASHBOARD_FALLBACK_HTML,
            error=str(exc),
        )
        return response, 200


@app.get("/video_feed")
def video_feed():
    if not MJPEG_ENABLED:
        return jsonify(
            {
                "ok": False,
                "error": (
                    "/video_feed 当前被启动参数禁用；"
                    "它只服务本地 AP 网页，不参与云端推流。"
                ),
            }
        ), 404
    return Response(
        _mjpeg_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers=NO_CACHE_HEADERS,
    )


@app.get("/snapshot.jpg")
def snapshot():
    return Response(
        _encode_current_frame(),
        mimetype="image/jpeg",
        headers=NO_CACHE_HEADERS,
    )


@app.get("/api/dashboard/status")
def api_dashboard_status():
    response = jsonify(_dashboard_status_payload())
    response.headers.update(NO_CACHE_HEADERS)
    return response


@app.post("/api/view_mode")
def api_view_mode():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "需要 JSON 参数"}), 400
    try:
        mode = _set_view_mode(str(payload.get("mode") or ""))
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify(
        {
            "ok": True,
            "view_mode": mode,
            "view_mode_label": _view_mode_label(mode),
            "view_mode_hint": _view_mode_hint(mode),
        }
    )


@app.get("/api/thermal_overlay_config")
def api_get_thermal_overlay_config():
    status = thermal_overlay.get_status()
    response = jsonify(
        {
            "ok": True,
            "config": thermal_overlay.get_config(),
            "status": status,
            "view_mode": _get_view_mode(),
        }
    )
    response.headers.update(NO_CACHE_HEADERS)
    return response


@app.post("/api/thermal_overlay_config")
def api_update_thermal_overlay_config():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "需要 JSON 参数"}), 400
    persist = bool(payload.pop("persist", False) or payload.pop("save", False))
    reset = bool(payload.pop("reset", False))
    try:
        if reset:
            status = thermal_overlay.reset_runtime_config(persist=persist)
        else:
            status = thermal_overlay.update_runtime_config(
                payload,
                persist=persist,
            )
        thermal_reader.set_enabled(status["enable_thermal_overlay"])
    except (TypeError, ValueError, OverflowError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify(
        {
            "ok": True,
            "config": thermal_overlay.get_config(),
            "status": _thermal_api_status(),
            "saved": persist,
        }
    )


@app.get("/api/records")
def api_records():
    recorder_status = local_recorder.get_status()
    response = jsonify(
        {
            "ok": True,
            "status": recorder_status,
            "records": local_recorder.list_records(),
        }
    )
    response.headers.update(NO_CACHE_HEADERS)
    return response


@app.get("/records/<path:filename>")
def serve_record(filename: str):
    path = local_recorder.resolve_record(filename)
    if path is None:
        return jsonify({"ok": False, "error": "record not found"}), 404
    return send_from_directory(
        str(path.parent),
        path.name,
        mimetype="video/mp4",
        as_attachment=False,
        conditional=True,
    )


@app.get("/api/events")
def api_events():
    response = jsonify(
        {
            "ok": True,
            "alarm": event_manager.get_status(),
            "events": event_manager.recent_events(),
        }
    )
    response.headers.update(NO_CACHE_HEADERS)
    return response


@app.post("/api/events/mark_uploaded")
def api_mark_event_uploaded():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "需要 JSON 参数"}), 400
    ok = event_manager.mark_uploaded(str(payload.get("event_id") or ""))
    return jsonify({"ok": ok})


@app.post("/api/local/control")
def api_local_control():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "需要 JSON 参数"}), 400
    action = str(payload.get("action") or "").strip()
    source = str(payload.get("source") or "local")
    result = control_adapter.execute_control_action(
        action,
        source=source,
        params=payload,
    )
    status_code = 400 if result.get("error") == "unsupported action" else 200
    return jsonify(result), status_code


@app.get("/api/status")
def api_status():
    status = camera.get_status()
    yolo_status = detector.get_status()
    distance_status = distance_estimator.get_status()
    lidar_status = lidar_reader.get_status()
    mapper_status = lidar_camera_mapper.get_status()
    thermal_status = _thermal_api_status()
    camera_opened = bool(status["camera_opened"])
    return jsonify(
        {
            "ok": camera_opened,
            "camera_opened": camera_opened,
            "active_device": status["active_device"],
            "capture_width": status["capture_width"],
            "capture_height": status["capture_height"],
            "actual_width": status["actual_width"],
            "actual_height": status["actual_height"],
            "stream_width": status["stream_width"],
            "stream_height": status["stream_height"],
            "fps": status["fps"],
            "error_message": status["error_message"],
            "message": "running" if camera_opened else status["message"],
            "yolo_enabled": yolo_status["enabled"],
            "yolo_ok": yolo_status["ok"],
            "yolo_model_path": yolo_status["model_path"],
            "yolo_infer_fps": yolo_status["infer_fps"],
            "yolo_last_count": yolo_status["last_count"],
            "yolo_error": yolo_status["error"],
            "vision_distance": distance_status,
            "lidar_enabled": LIDAR_ENABLED,
            "lidar_ok": lidar_status["ok"],
            "lidar_topic": lidar_status["scan_topic"],
            "lidar_scan_received": lidar_status["scan_received"],
            "lidar_points": lidar_status["valid_points"],
            "lidar_last_update_age_ms": lidar_status[
                "last_update_age_ms"
            ],
            "lidar_match_window_deg": LIDAR_MATCH_WINDOW_DEG,
            "lidar_camera_calibrated": mapper_status["calibrated"],
            "lidar_camera_k": mapper_status["k"],
            "lidar_camera_b": mapper_status["b"],
            "lidar_camera_mean_error_deg": mapper_status[
                "mean_abs_error_deg"
            ],
            "thermal_overlay_enabled": thermal_status[
                "thermal_overlay_enabled"
            ],
            "thermal_ok": thermal_status["thermal_ok"],
            "thermal_source": thermal_status["source"],
            "thermal_mode": thermal_status["mode"],
            "thermal_dx": thermal_status["dx"],
            "thermal_dy": thermal_status["dy"],
            "thermal_scale": thermal_status["scale"],
            "thermal_alpha": thermal_status["alpha"],
            "thermal_show_crosshair": thermal_status["show_crosshair"],
            "thermal_show_debug_boxes": thermal_status["show_debug_boxes"],
            "thermal_confirm_threshold": thermal_status[
                "thermal_confirm_threshold"
            ],
            "thermal_translation_loaded": thermal_status[
                "translation_loaded"
            ],
            "thermal_last_update_age_ms": thermal_status[
                "last_update_age_ms"
            ],
            "view_mode": _get_view_mode(),
            "thermal_overlay": thermal_overlay.get_config(),
            "direct_h264": _direct_h264_api_status(),
        }
    )


@app.get("/api/detections")
def api_detections():
    yolo_status = detector.get_status()
    detections = _latest_detections_snapshot()
    response = jsonify(
        {
            "ok": yolo_status["ok"],
            "count": len(detections),
            "detections": detections,
        }
    )
    response.headers.update(NO_CACHE_HEADERS)
    return response


@app.get("/api/lidar_status")
def api_lidar_status():
    response = jsonify(_lidar_api_status())
    response.headers.update(NO_CACHE_HEADERS)
    return response


@app.get("/api/lidar_camera_status")
def api_lidar_camera_status():
    response = jsonify(lidar_camera_mapper.get_status())
    response.headers.update(NO_CACHE_HEADERS)
    return response


@app.post("/api/lidar_camera/reload")
def api_reload_lidar_camera():
    return jsonify(lidar_camera_mapper.reload())


@app.get("/api/thermal_status")
def api_thermal_status():
    response = jsonify(_thermal_api_status())
    response.headers.update(NO_CACHE_HEADERS)
    return response


@app.post("/api/thermal/reload_translation")
def api_reload_thermal_translation():
    thermal_overlay.reload_translation()
    return jsonify(_thermal_api_status())


@app.post("/api/thermal/config")
def api_update_thermal_config():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not payload:
        return jsonify(
            {"ok": False, "error_message": "需要 JSON 参数"}
        ), 400
    try:
        overlay_status = thermal_overlay.update_runtime_config(payload)
        thermal_reader.set_enabled(
            overlay_status["enable_thermal_overlay"]
        )
    except (TypeError, ValueError, OverflowError) as exc:
        return jsonify(
            {"ok": False, "error_message": str(exc)}
        ), 400
    return jsonify(_thermal_api_status())


@app.post("/api/thermal/enable")
def api_enable_thermal():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "enable" not in payload:
        return jsonify(
            {"ok": False, "error_message": "需要 enable 参数"}
        ), 400
    enabled = bool(payload["enable"])
    thermal_overlay.set_enabled(enabled)
    thermal_reader.set_enabled(enabled)
    return jsonify(_thermal_api_status())


@app.get("/api/distance_status")
def distance_status():
    return jsonify(distance_estimator.get_status())


@app.post("/api/distance/reload_fit")
def reload_distance_fit():
    return jsonify(distance_estimator.reload_fit_result())


@app.post("/api/distance/config")
def update_distance_config():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not payload:
        return jsonify({"ok": False, "message": "需要 JSON 参数"}), 400
    try:
        status = distance_estimator.update_runtime_config(payload)
    except (TypeError, ValueError) as exc:
        return jsonify({"ok": False, "message": str(exc)}), 400
    return jsonify(status)


def main() -> None:
    global direct_streamer, MJPEG_ENABLED
    args = parse_args()
    direct_config = load_direct_h264_config()
    direct_config["enabled"] = bool(args.direct_rtmp)
    if args.direct_profile:
        direct_config["selected_profile"] = args.direct_profile
    if args.rtmp_url:
        direct_config["rtmp_url"] = args.rtmp_url
    direct_streamer = DirectH264Streamer(direct_config)
    # /video_feed 只服务本地 AP 页面或本地调试；云端推流不再使用它。
    MJPEG_ENABLED = not bool(args.disable_mjpeg)

    print("=" * 60)
    print("RDK X5 双链路本地 AP 仪表盘 / Direct H.264 可选")
    print(f"本地 Dashboard：http://<RDK_IP>:{PORT}/")
    print(
        "本地 AP MJPEG："
        + (
            f"http://<RDK_IP>:{PORT}/video_feed（仅本地 AP，不用于云端推流）"
            if MJPEG_ENABLED
            else "disabled"
        )
    )
    print(f"当前监听：{HOST}:{PORT}，按 Ctrl+C 安全退出")
    print(f"YOLO 模型：{detector.model_path}")
    print(f"draw_all_classes_debug={DRAW_ALL_CLASSES_DEBUG}")
    print(f"max_draw_boxes={MAX_DRAW_BOXES}")
    print(f"draw_conf_threshold={DRAW_CONF_THRESHOLD:.2f}")
    print(
        "本地 AP 图传性能："
        f"{STREAM_WIDTH}x{STREAM_HEIGHT}, "
        f"send_fps={STREAM_FPS:g}, generate_fps={FRAME_GENERATE_FPS:g}, "
        f"jpeg_quality={JPEG_QUALITY}"
    )
    distance_status_info = distance_estimator.get_status()
    print(
        "视觉估距："
        f"enabled={distance_status_info['enable_vision_distance']}, "
        f"calibrated={distance_status_info['calibrated']}, "
        f"person_fit_a={distance_status_info['person_fit_a']:.6f}"
    )
    lidar_status_info = lidar_reader.get_status()
    mapper_status_info = lidar_camera_mapper.get_status()
    print(
        "雷达距离："
        f"enabled={LIDAR_ENABLED}, "
        f"topic={lidar_status_info['scan_topic']}, "
        f"range={lidar_status_info['valid_min_m']:.2f}-"
        f"{lidar_status_info['valid_max_m']:.2f}m, "
        f"window=±{LIDAR_MATCH_WINDOW_DEG:.1f}°"
    )
    print(
        "雷达角度标定："
        f"calibrated={mapper_status_info['calibrated']}, "
        f"k={mapper_status_info['k']:.6f}, "
        f"b={mapper_status_info['b']:.6f}"
    )
    thermal_status_info = _thermal_api_status()
    print(
        "热成像叠加："
        f"enabled={thermal_status_info['thermal_overlay_enabled']}, "
        f"capture={thermal_status_info['capture_mode']}, "
        f"mode={thermal_status_info['mode']}, "
        f"dx={thermal_status_info['dx']}, "
        f"dy={thermal_status_info['dy']}, "
        f"alpha={thermal_status_info['alpha']:.2f}, "
        f"translation_loaded={thermal_status_info['translation_loaded']}"
    )
    direct_status_info = direct_streamer.get_stats()
    print(
        "Direct H.264："
        f"enabled={direct_status_info['enabled']}, "
        f"profile={direct_status_info['profile']}, "
        f"{direct_status_info['target_width']}x"
        f"{direct_status_info['target_height']}@"
        f"{direct_status_info['target_fps']:g}, "
        f"{direct_status_info['bitrate_kbps']} kbps, "
        f"GOP={direct_status_info['gop']}"
    )
    if direct_status_info["enabled"]:
        print(f"RTMP：{direct_status_info['rtmp_url']}")
        print(f"HTTP-FLV：{direct_status_info['http_flv_url']}")
    recorder_status_info = local_recorder.get_status()
    print(
        "本地录像："
        f"enabled={recorder_status_info['enabled']}, "
        f"path={recorder_status_info['path']}, "
        f"retention={recorder_status_info['retention_hours']}h, "
        f"{recorder_status_info['width']}x{recorder_status_info['height']}@"
        f"{recorder_status_info['fps']:g}, "
        f"{recorder_status_info['bitrate_kbps']} kbps"
    )
    print(
        "本地控制："
        f"backend={control_adapter.get_status()['backend']}, "
        "复用 /cmd_vel -> chassis_driver -> STM32"
    )
    print("=" * 60, flush=True)

    camera.start()
    detector.start()
    lidar_reader.start()
    thermal_reader.start()
    local_recorder.start()
    control_adapter.start()
    try:
        if MJPEG_ENABLED:
            _start_local_video_frame_loop()
        if direct_streamer.enabled:
            direct_streamer.start()
            _start_direct_frame_loop()
        app.run(
            host=HOST,
            port=PORT,
            threaded=True,
            use_reloader=False,
        )
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，正在退出...", flush=True)
    finally:
        _stop_local_video_frame_loop()
        _stop_direct_frame_loop()
        direct_streamer.stop()
        control_adapter.stop()
        local_recorder.stop()
        thermal_reader.stop()
        lidar_reader.stop()
        detector.stop()
        camera.stop()


if __name__ == "__main__":
    main()
