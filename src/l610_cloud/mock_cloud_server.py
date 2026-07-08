#!/usr/bin/env python3
"""L610 mock cloud server for local RDK/PC debugging.

这个 mock 只用于开发联调，不是最终云端主程序。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

try:
    from flask import Flask, jsonify, redirect, request, send_from_directory
except ModuleNotFoundError as exc:  # pragma: no cover - 运行环境依赖提示
    if exc.name != "flask":
        raise
    python_version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    local_venv_site = (
        Path(__file__).resolve().parent.parent
        / "video_demo"
        / ".venv"
        / "lib"
        / python_version
        / "site-packages"
    )
    if not local_venv_site.is_dir():
        raise RuntimeError("Flask 未安装，请先安装 video_demo/requirements.txt") from exc
    sys.path.insert(0, str(local_venv_site))
    from flask import Flask, jsonify, redirect, request, send_from_directory


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "mock_uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)

LATEST: Dict[str, Any] = {
    "heartbeat": None,
    "status": None,
    "alarm": None,
    "snapshot": None,
    "event_snapshot": None,
    "command_ack": None,
}
EVENTS: List[Dict[str, Any]] = []
COMMANDS: List[Dict[str, Any]] = []


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def append_event(kind: str, payload: Dict[str, Any]) -> None:
    EVENTS.append(
        {
            "kind": kind,
            "received_at": now_iso(),
            "payload": payload,
        }
    )
    del EVENTS[:-300]


def request_json() -> Dict[str, Any]:
    payload = request.get_json(silent=True)
    return payload if isinstance(payload, dict) else {}


@app.get("/api/l610/ping")
def api_ping():
    return jsonify({"ok": True, "timestamp": now_iso()})


@app.post("/api/l610/heartbeat")
def api_heartbeat():
    payload = request_json()
    LATEST["heartbeat"] = payload
    append_event("heartbeat", payload)
    return jsonify({"ok": True})


@app.post("/api/l610/status")
def api_status():
    payload = request_json()
    LATEST["status"] = payload
    append_event("status", payload)
    return jsonify({"ok": True})


@app.post("/api/l610/alarm")
def api_alarm():
    payload = request_json()
    LATEST["alarm"] = payload
    append_event("alarm", payload)
    return jsonify({"ok": True})


def save_uploaded_image(prefix: str) -> Dict[str, Any]:
    upload = request.files.get("image") or request.files.get("snapshot")
    if upload is None:
        return {"ok": False, "error": "missing image file"}
    filename = f"{prefix}_{int(time.time())}_{uuid.uuid4().hex[:8]}.jpg"
    path = UPLOAD_DIR / filename
    upload.save(path)
    form = dict(request.form.items())
    payload = {
        "ok": True,
        "filename": filename,
        "url": f"/mock_uploads/{filename}",
        "bytes": path.stat().st_size,
        "form": form,
        "received_at": now_iso(),
    }
    return payload


@app.post("/api/l610/snapshot")
def api_snapshot():
    payload = save_uploaded_image("latest_snapshot")
    LATEST["snapshot"] = payload
    append_event("snapshot", payload)
    status_code = 200 if payload.get("ok") else 400
    return jsonify(payload), status_code


@app.post("/api/l610/event_snapshot")
def api_event_snapshot():
    payload = save_uploaded_image("event_snapshot")
    LATEST["event_snapshot"] = payload
    append_event("event_snapshot", payload)
    status_code = 200 if payload.get("ok") else 400
    return jsonify(payload), status_code


@app.get("/api/l610/commands")
def api_commands():
    device_id = request.args.get("device_id", "")
    commands = [
        item
        for item in COMMANDS
        if not item.get("acked") and (not item.get("device_id") or item.get("device_id") == device_id)
    ]
    for command in commands:
        command.setdefault("delivered_at", now_iso())
    return jsonify({"ok": True, "commands": commands})


@app.post("/api/l610/command_ack")
def api_command_ack():
    payload = request_json()
    command_id = str(payload.get("command_id") or "")
    for command in COMMANDS:
        if str(command.get("command_id") or "") == command_id:
            command["acked"] = True
            command["ack"] = payload
            command["acked_at"] = now_iso()
    LATEST["command_ack"] = payload
    append_event("command_ack", payload)
    return jsonify({"ok": True})


@app.get("/api/l610/latest")
def api_latest():
    return jsonify(
        {
            "ok": True,
            "latest": LATEST,
            "commands": COMMANDS,
            "events_count": len(EVENTS),
        }
    )


@app.get("/api/l610/events")
def api_events():
    return jsonify({"ok": True, "events": EVENTS[-200:]})


@app.post("/mock/enqueue")
def mock_enqueue():
    payload = request_json() if request.is_json else {}
    action = str(request.form.get("action") or payload.get("action") or "").strip()
    if not action:
        return jsonify({"ok": False, "error": "missing action"}), 400
    device_id = str(request.form.get("device_id") or "rdk_x5_car_001")
    command = {
        "command_id": f"cmd_{int(time.time())}_{uuid.uuid4().hex[:6]}",
        "device_id": device_id,
        "action": action,
        "params": {},
        "created_at": now_iso(),
        "acked": False,
    }
    COMMANDS.append(command)
    append_event("mock_enqueue", command)
    return redirect("/")


@app.get("/mock_uploads/<path:filename>")
def mock_uploads(filename: str):
    return send_from_directory(UPLOAD_DIR, filename)


@app.get("/")
def index():
    latest_snapshot = LATEST.get("snapshot") or {}
    event_snapshot = LATEST.get("event_snapshot") or {}
    snapshot_url = latest_snapshot.get("url") or event_snapshot.get("url") or ""
    html = f"""
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>L610 Mock Cloud</title>
  <style>
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #07101f;
      color: #e8f7ff;
      padding: 24px;
    }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
    .card {{
      border: 1px solid rgba(80,220,255,.26);
      border-radius: 18px;
      background: rgba(255,255,255,.045);
      padding: 16px;
      box-shadow: 0 16px 40px rgba(0,0,0,.22);
    }}
    button {{
      margin: 4px 6px 4px 0;
      padding: 10px 14px;
      border: 0;
      border-radius: 999px;
      background: #34d5ff;
      color: #02101c;
      font-weight: 700;
      cursor: pointer;
    }}
    pre {{
      max-height: 320px;
      overflow: auto;
      white-space: pre-wrap;
      word-break: break-all;
      background: rgba(0,0,0,.24);
      border-radius: 12px;
      padding: 12px;
    }}
    img {{ max-width: 100%; border-radius: 12px; border: 1px solid rgba(255,255,255,.16); }}
  </style>
</head>
<body>
  <h1>L610 Mock Cloud Server</h1>
  <p>用于本地开发联调：收 heartbeat/status/alarm/snapshot，并模拟任务命令队列。</p>
  <form action="/mock/enqueue" method="post">
    <input name="device_id" value="rdk_x5_car_001">
    <button name="action" value="request_snapshot">请求最新截图</button>
    <button name="action" value="emergency_stop">急停</button>
    <button name="action" value="start_patrol">开始巡逻</button>
    <button name="action" value="stop_patrol">停止巡逻</button>
    <button name="action" value="standby">待机</button>
  </form>
  <div class="grid">
    <section class="card">
      <h2>最新状态</h2>
      <pre>{json.dumps(LATEST, ensure_ascii=False, indent=2)}</pre>
    </section>
    <section class="card">
      <h2>最新截图</h2>
      {f'<img src="{snapshot_url}">' if snapshot_url else '<p>暂无截图</p>'}
    </section>
    <section class="card">
      <h2>命令队列</h2>
      <pre>{json.dumps(COMMANDS, ensure_ascii=False, indent=2)}</pre>
    </section>
    <section class="card">
      <h2>最近事件</h2>
      <pre>{json.dumps(EVENTS[-40:], ensure_ascii=False, indent=2)}</pre>
    </section>
  </div>
</body>
</html>
"""
    return html


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="L610 本地 mock 云端")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5002)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
