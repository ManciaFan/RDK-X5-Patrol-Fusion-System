#!/usr/bin/env python3
"""RDK X5 L610 remote supervision agent V1.

定位：
- 通过 L610 网络主动连接云端监管平台。
- 上传心跳、状态、报警、最新截图和事件截图。
- 轮询任务级命令，只调用本地 /api/local/control。

安全边界：
- 不直接操作底盘串口。
- 不发布 /cmd_vel。
- 不自动拨号、不切换路由、不修改 L610 ECM 配置。
- L610 链路不是实时视频链路，本地实时视频仍走 AP dashboard。
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    import requests
except ModuleNotFoundError as exc:  # pragma: no cover - 运行环境依赖提示
    print(f"[L610Agent] 缺少依赖：{exc.name}", file=sys.stderr)
    raise

try:
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    HAS_CV2 = True
except ModuleNotFoundError:
    cv2 = None  # type: ignore
    np = None  # type: ignore
    HAS_CV2 = False


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = BASE_DIR / "l610_remote_config.json"
STATE_PATH = BASE_DIR / "l610_state.json"
EVENTS_PATH = BASE_DIR / "l610_events.jsonl"
LOG_DIR = BASE_DIR / "logs"
LOG_PATH = LOG_DIR / "l610_remote_agent.log"

LOCAL_CONTROL_ACTIONS = {
    "emergency_stop",
    "start_patrol",
    "stop_patrol",
    "standby",
}
VIEW_MODES = {"visible", "thermal", "fusion"}

DEFAULT_CONFIG: Dict[str, Any] = {
    "device_id": "rdk_x5_car_001",
    "cloud_base_url": "http://your-cloud-server:5001",
    "cloud_mode": "legacy_rdk",
    "legacy_rdk_endpoints": {
        "status": "/api/rdk/fusion_status",
        "snapshot": "/api/rdk/snapshot",
        "latest": "/api/rdk/latest",
        "latest_snapshot": "/api/rdk/latest_snapshot.jpg",
        "events": "/api/rdk/events",
    },
    "legacy_rdk_command_candidates": [
        "/api/rdk/commands",
        "/api/rdk/command",
        "/api/control/commands",
        "/api/l610/commands",
    ],
    "l610_endpoints": {
        "heartbeat": "/api/l610/heartbeat",
        "status": "/api/l610/status",
        "alarm": "/api/l610/alarm",
        "snapshot": "/api/l610/snapshot",
        "event_snapshot": "/api/l610/event_snapshot",
        "commands": "/api/l610/commands",
        "command_ack": "/api/l610/command_ack",
    },
    "status_interval_sec": 2.0,
    "heartbeat_interval_sec": 5.0,
    "command_poll_interval_sec": 1.0,
    "snapshot_min_interval_sec": 5.0,
    "alarm_cooldown_sec": 10.0,
    "local_status_url": "http://127.0.0.1:8080/api/dashboard/status",
    "local_snapshot_url": "http://127.0.0.1:8080/snapshot.jpg",
    "snapshot_width": 320,
    "snapshot_quality": 55,
    "person_alarm": {
        "enabled": True,
        "require_thermal_yes": False,
        "confidence_threshold": 0.65,
        "cooldown_sec": 10.0,
    },
    "network": {
        "preferred_interface_keywords": ["usb", "wwan", "enx", "ppp"],
        "connect_timeout_sec": 3.0,
        "request_timeout_sec": 5.0,
        "max_retry": 2,
    },
    "commands": {
        "allowed_actions": [
            "emergency_stop",
            "start_patrol",
            "stop_patrol",
            "standby",
            "request_snapshot",
            "set_view_mode",
            "alarm_on",
            "alarm_off",
        ]
    },
}


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)  # type: ignore[arg-type]
        else:
            result[key] = value
    return result


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as file_obj:
        loaded = json.load(file_obj)
    if not isinstance(loaded, dict):
        raise RuntimeError(f"{config_path} 顶层必须是 JSON object")
    return deep_merge(DEFAULT_CONFIG, loaded)


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    tmp_path = path.with_suffix(path.suffix + f".{uuid.uuid4().hex}.tmp")
    with tmp_path.open("w", encoding="utf-8") as file_obj:
        json.dump(payload, file_obj, ensure_ascii=False, indent=2)
        file_obj.write("\n")
    tmp_path.replace(path)


def append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file_obj:
        file_obj.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
        file_obj.write("\n")


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class L610RemoteAgent:
    """L610 远程监管 agent。

    这个类只做云端上报、任务级命令转发和本地状态文件维护。
    """

    def __init__(
        self,
        config: Dict[str, Any],
        *,
        config_path: Path = DEFAULT_CONFIG_PATH,
        dry_run: bool = False,
    ) -> None:
        self.config = config
        self.config_path = config_path
        self.dry_run = dry_run
        self.device_id = str(config.get("device_id") or "rdk_x5_car_001")
        self.cloud_base_url = str(config.get("cloud_base_url") or "").rstrip("/")
        if not self.cloud_base_url:
            raise RuntimeError("cloud_base_url 不能为空")
        self.cloud_mode = str(config.get("cloud_mode") or "legacy_rdk").strip()
        if self.cloud_mode not in {"legacy_rdk", "l610_api"}:
            raise RuntimeError("cloud_mode 只支持 legacy_rdk 或 l610_api")
        self.legacy_endpoints = dict(config.get("legacy_rdk_endpoints", {}))
        self.l610_endpoints = dict(config.get("l610_endpoints", {}))
        self.legacy_command_candidates = [
            str(item)
            for item in config.get("legacy_rdk_command_candidates", [])
            if str(item).strip()
        ]
        self.command_backend = "unknown"
        self.legacy_command_endpoint = ""
        self.legacy_command_ack_endpoint = ""
        self.legacy_command_probe_done = False

        self.status_interval = float(config.get("status_interval_sec", 2.0))
        self.heartbeat_interval = float(config.get("heartbeat_interval_sec", 5.0))
        self.command_interval = float(config.get("command_poll_interval_sec", 1.0))
        self.snapshot_min_interval = float(
            config.get("snapshot_min_interval_sec", 5.0)
        )
        self.alarm_cooldown = float(config.get("alarm_cooldown_sec", 10.0))
        self.local_status_url = str(config.get("local_status_url"))
        self.local_snapshot_url = str(config.get("local_snapshot_url"))
        self.local_control_url = self.local_status_url.replace(
            "/api/dashboard/status",
            "/api/local/control",
        )
        self.local_view_mode_url = self.local_status_url.replace(
            "/api/dashboard/status",
            "/api/view_mode",
        )

        network_config = config.get("network", {})
        self.connect_timeout = float(network_config.get("connect_timeout_sec", 3.0))
        self.request_timeout = float(network_config.get("request_timeout_sec", 5.0))
        self.max_retry = max(0, safe_int(network_config.get("max_retry", 2), 2))
        self.timeout: Tuple[float, float] = (
            self.connect_timeout,
            self.request_timeout,
        )

        commands_config = config.get("commands", {})
        allowed = commands_config.get("allowed_actions", [])
        self.allowed_actions = {str(item) for item in allowed if str(item).strip()}
        self.allowed_actions.add("set_view_mode")

        self.session = requests.Session()
        # 避免环境变量代理把 127.0.0.1 或 L610 直连请求劫持到开发代理端口。
        self.session.trust_env = False

        self.last_heartbeat_tick = 0.0
        self.last_status_tick = 0.0
        self.last_command_tick = 0.0
        self.last_snapshot_tick = 0.0
        self.last_alarm_tick = 0.0
        self.last_local_status: Dict[str, Any] = {}

        LOG_DIR.mkdir(parents=True, exist_ok=True)
        EVENTS_PATH.touch(exist_ok=True)
        self.state = self._load_existing_state()
        self.remote_alarm_enabled = bool(
            self.state.get("remote_alarm_enabled", True)
        )
        self.command_backend = str(
            self.state.get("command_backend") or self.command_backend
        )
        self.legacy_command_endpoint = str(
            self.state.get("legacy_command_endpoint") or ""
        )
        if self.legacy_command_endpoint:
            self.legacy_command_ack_endpoint = self._legacy_ack_endpoint_for(
                self.legacy_command_endpoint
            )
        self.upload_fail_count = safe_int(
            self.state.get("upload_fail_count", self.state.get("consecutive_failures", 0)),
            0,
        )
        self.command_fail_count = safe_int(self.state.get("command_fail_count", 0), 0)
        self.network_state: Dict[str, Any] = {}

        self._update_state(
            agent_running=True,
            running=True,
            dry_run=self.dry_run,
            cloud_base_url=self.cloud_base_url,
            cloud_mode=self.cloud_mode,
            config_path=str(self.config_path),
            remote_supervision=True,
            remote_alarm_enabled=self.remote_alarm_enabled,
            alarm_enabled=self.remote_alarm_enabled,
            upload_fail_count=self.upload_fail_count,
            command_fail_count=self.command_fail_count,
            command_backend=self.command_backend,
        )
        self._log(
            "INFO",
            "L610 remote agent started "
            f"device_id={self.device_id} cloud_base_url={self.cloud_base_url} "
            f"cloud_mode={self.cloud_mode} "
            f"dry_run={self.dry_run}",
        )

    def run_forever(self) -> None:
        self._log("INFO", "进入常驻运行；Ctrl+C 安全退出")
        try:
            while True:
                self.step(force=False)
                time.sleep(0.2)
        except KeyboardInterrupt:
            self._log("INFO", "收到 Ctrl+C，准备退出")
        finally:
            self.shutdown()

    def run_once(self) -> None:
        self._log("INFO", "执行单次测试轮次")
        try:
            self.step(force=True)
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        self._update_state(agent_running=False, running=False)
        self._log("INFO", "agent 已退出")

    def step(self, *, force: bool = False) -> None:
        now = time.monotonic()
        need_local_status = (
            force
            or now - self.last_status_tick >= self.status_interval
            or now - self.last_heartbeat_tick >= self.heartbeat_interval
        )
        local_status = (
            self._get_local_status() if need_local_status else self.last_local_status
        )

        if force or now - self.last_heartbeat_tick >= self.heartbeat_interval:
            self._send_heartbeat()
            self.last_heartbeat_tick = now

        if force or now - self.last_command_tick >= self.command_interval:
            self._poll_commands()
            self.last_command_tick = now

        if force or now - self.last_status_tick >= self.status_interval:
            self._check_person_alarm(local_status)
            self._send_status(local_status)
            self.last_status_tick = now

        if force or now - self.last_snapshot_tick >= self.snapshot_min_interval:
            self.upload_snapshot(reason="periodic")
            self.last_snapshot_tick = now

        self._write_state()

    def _get_local_status(self) -> Dict[str, Any]:
        try:
            response = self.session.get(self.local_status_url, timeout=(1.0, 2.0))
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, dict):
                self.last_local_status = payload
                return payload
            raise RuntimeError("dashboard status payload is not object")
        except Exception as exc:
            message = f"local status unavailable: {exc}"
            self._mark_upload_failure(message, local_failure=True)
            fallback = {
                "ok": False,
                "error": message,
                "camera_ok": False,
                "yolo_ok": False,
                "person_count": 0,
                "nearest_target": {},
                "thermal_status_text": "OFFLINE",
            }
            self.last_local_status = fallback
            return fallback

    def _send_heartbeat(self) -> bool:
        network = self._detect_network()
        if self.cloud_mode == "legacy_rdk":
            timestamp = now_iso()
            self._update_state(
                last_heartbeat_at=timestamp,
                network=network,
                network_interface=network.get("candidate_l610_interface")
                or network.get("default_interface")
                or "",
            )
            self._log(
                "INFO",
                "legacy_rdk 模式：heartbeat 合并到 fusion_status，不单独 POST",
            )
            return True

        payload = {
            "device_id": self.device_id,
            "timestamp": now_iso(),
            "online": True,
            "network": {
                "interface": network.get("candidate_l610_interface")
                or network.get("default_interface")
                or "",
                "route": network.get("default_route", ""),
                "ip": network.get("ip_list", ""),
                "default_route": network.get("default_route", ""),
                "ip_list": network.get("ip_list", ""),
                "candidate_l610_interface": network.get(
                    "candidate_l610_interface", ""
                ),
                "cloud_reachable": bool(network.get("cloud_reachable")),
            },
        }
        endpoint = str(self.l610_endpoints.get("heartbeat") or "/api/l610/heartbeat")
        ok = self._post_json(endpoint, payload, fail_kind="upload")
        if ok:
            self._update_state(last_heartbeat_at=payload["timestamp"])
        return ok

    def _send_status(self, local_status: Dict[str, Any]) -> bool:
        if self.cloud_mode == "legacy_rdk":
            payload = self._build_legacy_status_payload(local_status)
            endpoint = str(
                self.legacy_endpoints.get("status") or "/api/rdk/fusion_status"
            )
        else:
            payload = self._build_status_payload(local_status)
            endpoint = str(self.l610_endpoints.get("status") or "/api/l610/status")
        ok = self._post_json(endpoint, payload, fail_kind="upload")
        if ok:
            self._update_state(
                last_status_upload_at=payload["timestamp"],
                last_status_at=payload["timestamp"],
            )
        return ok

    def _build_status_payload(self, local_status: Dict[str, Any]) -> Dict[str, Any]:
        nearest_target = local_status.get("nearest_target")
        if not isinstance(nearest_target, dict):
            nearest_target = {}
        return {
            "device_id": self.device_id,
            "timestamp": now_iso(),
            "mode": str(local_status.get("mode") or "unknown"),
            "camera_ok": bool(local_status.get("camera_ok")),
            "yolo_ok": bool(local_status.get("yolo_ok")),
            "display_fps": safe_float(local_status.get("display_fps"), 0.0),
            "yolo_fps": safe_float(local_status.get("yolo_fps"), 0.0),
            "person_count": safe_int(local_status.get("person_count"), 0),
            "nearest_target": nearest_target,
            "thermal_status_text": str(
                local_status.get("thermal_status_text") or "OFFLINE"
            ),
            "lidar_ok": bool(local_status.get("lidar_ok")),
            "view_mode": str(local_status.get("view_mode") or "unknown"),
            "alarm_active": bool(local_status.get("last_alarm")),
        }

    def _build_legacy_status_payload(self, local_status: Dict[str, Any]) -> Dict[str, Any]:
        nearest_target = local_status.get("nearest_target")
        if not isinstance(nearest_target, dict):
            nearest_target = {}
        timestamp = now_iso()
        person_count = safe_int(local_status.get("person_count"), 0)
        last_alarm = self.state.get("last_alarm") or local_status.get("last_alarm")
        if not isinstance(last_alarm, dict):
            last_alarm = None
        network = self.network_state or self.state.get("network") or {}
        if not isinstance(network, dict):
            network = {}
        detections: List[Dict[str, Any]] = []
        if nearest_target:
            detections.append(dict(nearest_target))
        return {
            "device_id": self.device_id,
            "timestamp": timestamp,
            "source": "l610_remote_agent",
            "link_type": "L610",
            "online": True,
            "cloud_mode": self.cloud_mode,
            "mode": str(local_status.get("mode") or "unknown"),
            "camera_ok": bool(local_status.get("camera_ok")),
            "yolo_ok": bool(local_status.get("yolo_ok")),
            "display_fps": safe_float(local_status.get("display_fps"), 0.0),
            "fps": safe_float(local_status.get("display_fps"), 0.0),
            "yolo_fps": safe_float(local_status.get("yolo_fps"), 0.0),
            "person_count": person_count,
            "detections_count": person_count,
            "detections": detections,
            "nearest_target": nearest_target,
            "thermal_status_text": str(
                local_status.get("thermal_status_text") or "OFFLINE"
            ),
            "lidar_ok": bool(local_status.get("lidar_ok")),
            "view_mode": str(local_status.get("view_mode") or "unknown"),
            "alarm_active": bool(last_alarm),
            "last_alarm": last_alarm,
            "current_action": str(local_status.get("mode") or "patrol"),
            "safety_state": "normal",
            "message": "RDK L610 legacy status uploaded",
            "l610": {
                "cloud_connected": bool(
                    self.state.get("cloud_connected")
                    or network.get("cloud_reachable")
                ),
                "last_heartbeat_at": self.state.get("last_heartbeat_at", ""),
                "network": network,
                "cloud_mode": self.cloud_mode,
                "command_backend": self.command_backend,
            },
        }

    def _check_person_alarm(self, local_status: Dict[str, Any]) -> None:
        if not self.remote_alarm_enabled:
            return

        alarm_config = self.config.get("person_alarm", {})
        if not bool(alarm_config.get("enabled", True)):
            return
        if not bool(local_status.get("yolo_ok")):
            return
        if safe_int(local_status.get("person_count"), 0) <= 0:
            return

        nearest = local_status.get("nearest_target")
        if not isinstance(nearest, dict):
            return
        class_name = str(nearest.get("class_name") or "").strip().lower()
        if class_name != "person":
            return

        confidence = safe_float(nearest.get("confidence"), 0.0)
        threshold = safe_float(alarm_config.get("confidence_threshold"), 0.65)
        if confidence < threshold:
            return

        thermal_status_text = str(
            local_status.get("thermal_status_text")
            or nearest.get("thermal_status_text")
            or "OFFLINE"
        ).upper()
        if bool(alarm_config.get("require_thermal_yes", False)):
            if thermal_status_text != "YES":
                return

        cooldown = safe_float(
            alarm_config.get("cooldown_sec"),
            self.alarm_cooldown,
        )
        now = time.monotonic()
        if now - self.last_alarm_tick < cooldown:
            return

        timestamp = now_iso()
        event_id = f"person_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        distance = nearest.get("distance_m")
        distance_m: Optional[float]
        try:
            distance_m = None if distance is None else round(float(distance), 3)
        except (TypeError, ValueError):
            distance_m = None

        payload = {
            "device_id": self.device_id,
            "event_id": event_id,
            "timestamp": timestamp,
            "type": "person_detected",
            "level": "warning",
            "class_name": "person",
            "confidence": round(confidence, 3),
            "distance_m": distance_m,
            "thermal_status_text": thermal_status_text,
            "message": "Person detected by RDK X5 patrol terminal",
        }
        append_jsonl(
            EVENTS_PATH,
            {
                "kind": "alarm",
                "timestamp": timestamp,
                "device_id": self.device_id,
                "event_id": event_id,
                "payload": payload,
            },
        )
        self._log(
            "WARN",
            "触发人员报警 "
            f"event_id={event_id} conf={confidence:.3f} thermal={thermal_status_text}",
        )
        if self.cloud_mode == "legacy_rdk":
            self._update_state(last_alarm_at=timestamp, last_alarm=payload)
        else:
            endpoint = str(self.l610_endpoints.get("alarm") or "/api/l610/alarm")
            if self._post_json(endpoint, payload, fail_kind="upload"):
                self._update_state(last_alarm_at=timestamp, last_alarm=payload)

        event_snapshot_endpoint = (
            str(self.legacy_endpoints.get("snapshot") or "/api/rdk/snapshot")
            if self.cloud_mode == "legacy_rdk"
            else str(
                self.l610_endpoints.get("event_snapshot")
                or "/api/l610/event_snapshot"
            )
        )
        self.upload_snapshot(
            reason="alarm",
            event_id=event_id,
            event_type="person_detected",
            endpoint=event_snapshot_endpoint,
        )
        self.last_alarm_tick = now

    def upload_snapshot(
        self,
        *,
        reason: str,
        event_id: Optional[str] = None,
        event_type: Optional[str] = None,
        endpoint: Optional[str] = None,
    ) -> bool:
        snapshot_path = self._fetch_resized_snapshot()
        if snapshot_path is None:
            return False

        timestamp = now_iso()
        if endpoint is None:
            endpoint = (
                str(self.legacy_endpoints.get("snapshot") or "/api/rdk/snapshot")
                if self.cloud_mode == "legacy_rdk"
                else str(self.l610_endpoints.get("snapshot") or "/api/l610/snapshot")
            )
        data = {
            "device_id": self.device_id,
            "timestamp": timestamp,
        }
        if self.cloud_mode == "legacy_rdk":
            data["reason"] = reason
            if event_id:
                data["event_id"] = event_id
            if event_type:
                data["event_type"] = event_type
            meta = {
                "device_id": self.device_id,
                "timestamp": timestamp,
                "source": "l610_remote_agent",
                "link_type": "L610",
                "cloud_mode": self.cloud_mode,
                "reason": reason,
                "event_id": event_id or "",
                "event_type": event_type or "",
                "snapshot_width": self.config.get("snapshot_width"),
                "snapshot_quality": self.config.get("snapshot_quality"),
            }
            data["meta"] = json.dumps(meta, ensure_ascii=False)
        elif endpoint.endswith("/event_snapshot"):
            data["event_id"] = event_id or ""
            data["event_type"] = event_type or "event"
        else:
            data["reason"] = reason

        try:
            ok = self._post_multipart(
                endpoint,
                data=data,
                image_path=snapshot_path,
                fail_kind="upload",
            )
            if ok:
                self._update_state(
                    last_snapshot_upload_at=timestamp,
                    last_snapshot_at=timestamp,
                )
            return ok
        finally:
            try:
                snapshot_path.unlink(missing_ok=True)
            except OSError as exc:
                self._log("WARN", f"删除临时截图失败: {exc}")

    def _fetch_resized_snapshot(self) -> Optional[Path]:
        try:
            response = self.session.get(self.local_snapshot_url, timeout=(1.0, 3.0))
            response.raise_for_status()
            image_bytes = response.content
        except Exception as exc:
            self._mark_upload_failure(f"snapshot fetch failed: {exc}", local_failure=True)
            return None

        temp_path = Path("/tmp") / f"l610_snapshot_{uuid.uuid4().hex}.jpg"
        if not HAS_CV2:
            self._log(
                "WARN",
                "cv2/numpy 不可用，临时上传原始 snapshot；建议安装 OpenCV 以启用缩放压缩",
            )
            temp_path.write_bytes(image_bytes)
            return temp_path

        try:
            raw = np.frombuffer(image_bytes, dtype=np.uint8)  # type: ignore[union-attr]
            frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)  # type: ignore[union-attr]
            if frame is None:
                raise RuntimeError("cv2.imdecode returned None")
            height, width = frame.shape[:2]
            target_width = max(32, safe_int(self.config.get("snapshot_width"), 320))
            target_height = max(1, int(height * target_width / max(1, width)))
            resized = cv2.resize(  # type: ignore[union-attr]
                frame,
                (target_width, target_height),
                interpolation=cv2.INTER_AREA,  # type: ignore[union-attr]
            )
            quality = max(20, min(95, safe_int(self.config.get("snapshot_quality"), 55)))
            ok = cv2.imwrite(  # type: ignore[union-attr]
                str(temp_path),
                resized,
                [cv2.IMWRITE_JPEG_QUALITY, quality],  # type: ignore[union-attr]
            )
            if not ok:
                raise RuntimeError("cv2.imwrite failed")
            return temp_path
        except Exception as exc:
            self._mark_upload_failure(f"snapshot resize failed: {exc}", local_failure=True)
            return None

    def _poll_commands(self) -> None:
        if self.cloud_mode == "legacy_rdk":
            self._poll_legacy_commands()
            return

        endpoint = str(self.l610_endpoints.get("commands") or "/api/l610/commands")
        params = {"device_id": self.device_id}
        if self.dry_run:
            self._log("INFO", f"[DRY-RUN] GET {endpoint} params={params}")
            return
        payload = self._get_json(
            endpoint,
            params=params,
            fail_kind="command",
        )
        if payload is None:
            return
        commands = self._normalize_commands(payload)
        for command in commands:
            self._handle_remote_command(command)

    def _poll_legacy_commands(self) -> None:
        if self.dry_run:
            self._log(
                "INFO",
                "[DRY-RUN] legacy_rdk command polling disabled unless a real "
                "legacy command endpoint is discovered",
            )
            self.command_backend = "unavailable"
            self._update_state(
                command_backend=self.command_backend,
                command_backend_unavailable=True,
            )
            return

        payload = self._discover_or_get_legacy_commands()
        if payload is None:
            return
        commands = self._normalize_commands(payload)
        for command in commands:
            self._handle_remote_command(command)

    def _discover_or_get_legacy_commands(self) -> Optional[Any]:
        params = {"device_id": self.device_id}
        if self.legacy_command_endpoint:
            if not self.legacy_command_ack_endpoint:
                self.legacy_command_ack_endpoint = self._legacy_ack_endpoint_for(
                    self.legacy_command_endpoint
                )
            return self._get_json(
                self.legacy_command_endpoint,
                params=params,
                fail_kind="command",
            )

        if self.legacy_command_probe_done:
            return None

        self.legacy_command_probe_done = True
        for endpoint in self.legacy_command_candidates:
            try:
                response = self.session.get(
                    self.cloud_base_url + endpoint,
                    params=params,
                    timeout=self.timeout,
                )
            except Exception as exc:
                self._log("WARN", f"legacy command probe failed {endpoint}: {exc}")
                continue

            if response.status_code < 400:
                self.legacy_command_endpoint = endpoint
                self.legacy_command_ack_endpoint = self._legacy_ack_endpoint_for(endpoint)
                self.command_backend = "available"
                self._update_state(
                    command_backend=self.command_backend,
                    command_backend_unavailable=False,
                    legacy_command_endpoint=self.legacy_command_endpoint,
                )
                self._log("INFO", f"发现 legacy command endpoint: {endpoint}")
                try:
                    return response.json()
                except ValueError:
                    return None

            if response.status_code not in {404, 405}:
                self._log(
                    "WARN",
                    f"legacy command probe {endpoint} HTTP {response.status_code}",
                )

        self.command_backend = "unavailable"
        self._update_state(
            command_backend=self.command_backend,
            command_backend_unavailable=True,
            legacy_command_endpoint="",
        )
        self._log("INFO", "旧云端未发现命令接口，标记 command_backend=unavailable")
        return None

    def _legacy_ack_endpoint_for(self, command_endpoint: str) -> str:
        if command_endpoint.startswith("/api/l610/"):
            return str(self.l610_endpoints.get("command_ack") or "/api/l610/command_ack")
        return "/api/rdk/command_ack"

    def _normalize_commands(self, payload: Any) -> List[Dict[str, Any]]:
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        if isinstance(payload, dict):
            commands = payload.get("commands", [])
            if isinstance(commands, list):
                return [item for item in commands if isinstance(item, dict)]
        return []

    def _handle_remote_command(self, command: Dict[str, Any]) -> None:
        action = str(command.get("action") or "").strip()
        command_id = str(
            command.get("command_id") or command.get("id") or uuid.uuid4().hex
        )
        status = "failed"
        message = "command failed"

        if action not in self.allowed_actions:
            status = "rejected"
            message = "unsupported remote task command"
            self._log(
                "WARN",
                f"REMOTE_COMMAND_REJECTED_UNSAFE action={action} command_id={command_id}",
            )
        elif action in LOCAL_CONTROL_ACTIONS:
            ok, message = self._post_local_control(action, command)
            status = "done" if ok else "failed"
        elif action == "set_view_mode":
            ok, message = self._post_local_view_mode(command)
            status = "done" if ok else "failed"
        elif action == "request_snapshot":
            ok = self.upload_snapshot(reason="manual_request")
            status = "done" if ok else "failed"
            message = "snapshot uploaded" if ok else "snapshot upload failed"
        elif action == "alarm_on":
            self.remote_alarm_enabled = True
            self._update_state(remote_alarm_enabled=True, alarm_enabled=True)
            status = "done"
            message = "remote alarm enabled"
        elif action == "alarm_off":
            self.remote_alarm_enabled = False
            self._update_state(remote_alarm_enabled=False, alarm_enabled=False)
            status = "done"
            message = "remote alarm disabled"
        else:
            status = "rejected"
            message = "unsupported remote task command"

        timestamp = now_iso()
        self._update_state(last_command_at=timestamp)
        append_jsonl(
            EVENTS_PATH,
            {
                "kind": "command",
                "timestamp": timestamp,
                "device_id": self.device_id,
                "command_id": command_id,
                "action": action,
                "status": status,
                "message": message,
                "command": command,
            },
        )
        self._ack_command(command_id, action, status, message)

    def _post_local_control(
        self,
        action: str,
        command: Dict[str, Any],
    ) -> Tuple[bool, str]:
        payload = {
            "action": action,
            "source": "l610_remote",
            "remote_command": command,
        }
        if self.dry_run:
            self._log(
                "INFO",
                f"[DRY-RUN] POST local control {self.local_control_url} "
                f"json={json.dumps(payload, ensure_ascii=False)}",
            )
            return True, "dry-run local control skipped"
        try:
            response = self.session.post(
                self.local_control_url,
                json=payload,
                timeout=(1.0, 2.0),
            )
            text = response.text[:200]
            if response.status_code >= 400:
                self._mark_command_failure(
                    f"local control HTTP {response.status_code}: {text}"
                )
                return False, text or f"local control HTTP {response.status_code}"
            try:
                result = response.json()
            except ValueError:
                result = {"ok": True, "message": text}
            if isinstance(result, dict) and result.get("ok") is False:
                return False, str(result.get("error") or result.get("message") or text)
            return True, str(
                result.get("message") if isinstance(result, dict) else "local control ok"
            )
        except Exception as exc:
            message = f"local control failed: {exc}"
            self._mark_command_failure(message)
            return False, message

    def _post_local_view_mode(self, command: Dict[str, Any]) -> Tuple[bool, str]:
        params = command.get("params")
        if not isinstance(params, dict):
            return False, "set_view_mode params must be object"
        mode = str(params.get("mode") or "").strip().lower()
        if mode not in VIEW_MODES:
            return False, "mode must be visible, thermal or fusion"

        payload = {"mode": mode}
        if self.dry_run:
            self._log(
                "INFO",
                f"[DRY-RUN] POST local view mode {self.local_view_mode_url} "
                f"json={json.dumps(payload, ensure_ascii=False)}",
            )
            return True, f"view mode set to {mode}"
        try:
            response = self.session.post(
                self.local_view_mode_url,
                json=payload,
                timeout=(1.0, 2.0),
            )
            text = response.text[:200]
            if response.status_code >= 400:
                message = f"local view mode HTTP {response.status_code}: {text}"
                self._mark_command_failure(message)
                return False, message
            try:
                result = response.json()
            except ValueError:
                result = {"ok": True, "message": text}
            if isinstance(result, dict) and result.get("ok") is False:
                message = str(result.get("error") or result.get("message") or text)
                self._mark_command_failure(message)
                return False, message
            return True, f"view mode set to {mode}"
        except Exception as exc:
            message = f"local view mode failed: {exc}"
            self._mark_command_failure(message)
            return False, message

    def _ack_command(
        self,
        command_id: str,
        action: str,
        status: str,
        message: str,
    ) -> bool:
        payload = {
            "device_id": self.device_id,
            "command_id": command_id,
            "action": action,
            "status": status,
            "message": message,
        }
        if self.cloud_mode == "legacy_rdk":
            if not self.legacy_command_ack_endpoint:
                self._log(
                    "INFO",
                    "legacy_rdk 未发现 command ack 接口，本地记录 ack 即可",
                )
                return True
            endpoint = self.legacy_command_ack_endpoint
        else:
            endpoint = str(
                self.l610_endpoints.get("command_ack") or "/api/l610/command_ack"
            )
        return self._post_json(endpoint, payload, fail_kind="command")

    def _post_json(
        self,
        endpoint: str,
        payload: Dict[str, Any],
        *,
        fail_kind: str,
    ) -> bool:
        if self.dry_run:
            self._log(
                "INFO",
                f"[DRY-RUN] POST {endpoint} json="
                f"{json.dumps(payload, ensure_ascii=False)[:1200]}",
            )
            return True

        url = self.cloud_base_url + endpoint
        last_error = ""
        for attempt in range(1, self.max_retry + 2):
            try:
                response = self.session.post(url, json=payload, timeout=self.timeout)
                if response.status_code < 400:
                    self._mark_success()
                    return True
                last_error = (
                    f"{endpoint} HTTP {response.status_code}: "
                    f"{response.text[:200]}"
                )
            except Exception as exc:
                last_error = f"{endpoint} failed: {exc}"
            if attempt <= self.max_retry:
                time.sleep(0.2 * attempt)

        if fail_kind == "command":
            self._mark_command_failure(last_error)
        else:
            self._mark_upload_failure(last_error)
        return False

    def _post_multipart(
        self,
        endpoint: str,
        *,
        data: Dict[str, str],
        image_path: Path,
        fail_kind: str,
    ) -> bool:
        if self.dry_run:
            size = image_path.stat().st_size if image_path.exists() else 0
            self._log(
                "INFO",
                f"[DRY-RUN] POST {endpoint} multipart data={data} "
                f"image={image_path} bytes={size}",
            )
            return True

        url = self.cloud_base_url + endpoint
        last_error = ""
        for attempt in range(1, self.max_retry + 2):
            try:
                with image_path.open("rb") as file_obj:
                    upload_name = (
                        "snapshot.jpg"
                        if self.cloud_mode == "legacy_rdk"
                        else image_path.name
                    )
                    files = {
                        "image": (
                            upload_name,
                            file_obj,
                            "image/jpeg",
                        )
                    }
                    response = self.session.post(
                        url,
                        data=data,
                        files=files,
                        timeout=self.timeout,
                    )
                if response.status_code < 400:
                    self._mark_success()
                    return True
                last_error = (
                    f"{endpoint} HTTP {response.status_code}: "
                    f"{response.text[:200]}"
                )
            except Exception as exc:
                last_error = f"{endpoint} failed: {exc}"
            if attempt <= self.max_retry:
                time.sleep(0.2 * attempt)

        if fail_kind == "command":
            self._mark_command_failure(last_error)
        else:
            self._mark_upload_failure(last_error)
        return False

    def _get_json(
        self,
        endpoint: str,
        *,
        params: Dict[str, str],
        fail_kind: str,
    ) -> Optional[Any]:
        url = self.cloud_base_url + endpoint
        last_error = ""
        for attempt in range(1, self.max_retry + 2):
            try:
                response = self.session.get(url, params=params, timeout=self.timeout)
                if response.status_code < 400:
                    self._mark_success()
                    return response.json()
                last_error = (
                    f"{endpoint} HTTP {response.status_code}: "
                    f"{response.text[:200]}"
                )
            except Exception as exc:
                last_error = f"{endpoint} failed: {exc}"
            if attempt <= self.max_retry:
                time.sleep(0.2 * attempt)

        if fail_kind == "command":
            self._mark_command_failure(last_error)
        else:
            self._mark_upload_failure(last_error)
        return None

    def _detect_network(self) -> Dict[str, Any]:
        route_text = self._run_text(["ip", "route"], timeout=1.5)
        ip_list = self._run_text(["hostname", "-I"], timeout=1.5).strip()
        link_text = self._run_text(["ip", "-o", "link", "show"], timeout=1.5)

        default_route = ""
        default_interface = ""
        for line in route_text.splitlines():
            if line.startswith("default "):
                default_route = line.strip()
                parts = line.split()
                if "dev" in parts:
                    idx = parts.index("dev")
                    if idx + 1 < len(parts):
                        default_interface = parts[idx + 1]
                break

        interfaces = self._parse_interfaces(route_text, link_text)
        keywords = [
            str(item).lower()
            for item in self.config.get("network", {}).get(
                "preferred_interface_keywords",
                ["usb", "wwan", "enx", "ppp"],
            )
        ]
        candidate = ""
        for iface in interfaces:
            lowered = iface.lower()
            if any(keyword in lowered for keyword in keywords):
                candidate = iface
                break

        cloud_reachable = False if self.dry_run else self._cloud_ping()
        network = {
            "default_route": default_route,
            "default_interface": default_interface,
            "ip_list": ip_list,
            "interfaces": interfaces,
            "candidate_l610_interface": candidate,
            "cloud_reachable": cloud_reachable,
        }
        self.network_state = network
        self._update_state(
            network=network,
            network_interface=candidate or default_interface or "",
        )
        return network

    def _cloud_ping(self) -> bool:
        if self.cloud_mode == "legacy_rdk":
            paths = (str(self.legacy_endpoints.get("latest") or "/api/rdk/latest"), "/")
        else:
            paths = ("/api/l610/ping", "/")
        for path in paths:
            try:
                response = self.session.get(
                    self.cloud_base_url + path,
                    timeout=(self.connect_timeout, min(2.0, self.request_timeout)),
                )
                if response.status_code < 500:
                    return True
            except Exception:
                continue
        return False

    def _parse_interfaces(self, route_text: str, link_text: str) -> List[str]:
        interfaces: List[str] = []
        for line in route_text.splitlines():
            parts = line.split()
            if "dev" in parts:
                idx = parts.index("dev")
                if idx + 1 < len(parts):
                    interfaces.append(parts[idx + 1])
        for line in link_text.splitlines():
            # 2: enx001122334455: <BROADCAST,...>
            parts = line.split(":", 2)
            if len(parts) >= 2:
                iface = parts[1].strip()
                if iface and iface != "lo":
                    interfaces.append(iface)
        unique: List[str] = []
        for iface in interfaces:
            if iface not in unique:
                unique.append(iface)
        return unique

    def _run_text(self, cmd: Iterable[str], *, timeout: float) -> str:
        try:
            result = subprocess.run(
                list(cmd),
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            return (result.stdout or "").strip()
        except Exception as exc:
            return f"ERROR: {exc}"

    def _mark_success(self) -> None:
        self.upload_fail_count = 0
        self._update_state(
            cloud_connected=True,
            l610_cloud_connected=True,
            upload_fail_count=self.upload_fail_count,
            consecutive_failures=self.upload_fail_count,
            last_error="",
        )

    def _mark_upload_failure(
        self,
        message: str,
        *,
        local_failure: bool = False,
    ) -> None:
        self.upload_fail_count += 1
        self._log("WARN", message)
        self._update_state(
            cloud_connected=False if not local_failure else self.state.get("cloud_connected", False),
            l610_cloud_connected=False
            if not local_failure
            else self.state.get("l610_cloud_connected", False),
            upload_fail_count=self.upload_fail_count,
            consecutive_failures=self.upload_fail_count,
            last_error=message,
        )

    def _mark_command_failure(self, message: str) -> None:
        self.command_fail_count += 1
        self._log("WARN", message)
        self._update_state(
            command_fail_count=self.command_fail_count,
            last_error=message,
        )

    def _load_existing_state(self) -> Dict[str, Any]:
        default_state: Dict[str, Any] = {
            "device_id": self.device_id,
            "agent_running": False,
            "running": False,
            "cloud_connected": False,
            "l610_cloud_connected": False,
            "last_heartbeat_at": "",
            "last_status_upload_at": "",
            "last_status_at": "",
            "last_command_at": "",
            "last_snapshot_upload_at": "",
            "last_snapshot_at": "",
            "last_alarm_at": "",
            "last_alarm": None,
            "upload_fail_count": 0,
            "command_fail_count": 0,
            "consecutive_failures": 0,
            "last_error": "",
            "cloud_base_url": self.cloud_base_url,
            "cloud_mode": self.cloud_mode,
            "command_backend": "unknown",
            "command_backend_unavailable": False,
            "legacy_command_endpoint": "",
            "network": {},
            "network_interface": "",
            "remote_supervision": True,
            "remote_alarm_enabled": True,
            "alarm_enabled": True,
            "updated_at": "",
        }
        if STATE_PATH.is_file():
            try:
                with STATE_PATH.open("r", encoding="utf-8") as file_obj:
                    loaded = json.load(file_obj)
                if isinstance(loaded, dict):
                    default_state.update(loaded)
            except (OSError, json.JSONDecodeError):
                pass
        return default_state

    def _update_state(self, **items: Any) -> None:
        self.state.update(items)
        self.state["device_id"] = self.device_id
        self.state["cloud_base_url"] = self.cloud_base_url
        self.state["cloud_mode"] = self.cloud_mode
        self.state["command_backend"] = self.state.get(
            "command_backend",
            self.command_backend,
        )
        self.state["agent_running"] = bool(self.state.get("agent_running"))
        self.state["running"] = bool(self.state.get("running"))
        self.state["remote_supervision"] = True
        self.state["remote_alarm_enabled"] = bool(
            self.state.get("remote_alarm_enabled", self.remote_alarm_enabled)
        )
        self.state["alarm_enabled"] = self.state["remote_alarm_enabled"]
        self.state["upload_fail_count"] = safe_int(
            self.state.get("upload_fail_count"),
            self.upload_fail_count,
        )
        self.state["command_fail_count"] = safe_int(
            self.state.get("command_fail_count"),
            self.command_fail_count,
        )
        self.state["consecutive_failures"] = self.state["upload_fail_count"]
        self.state["last_status_at"] = self.state.get("last_status_upload_at", "")
        self.state["last_snapshot_at"] = self.state.get("last_snapshot_upload_at", "")
        self.state["updated_at"] = now_iso()
        self._write_state()

    def _write_state(self) -> None:
        try:
            atomic_write_json(STATE_PATH, self.state)
        except OSError as exc:
            self._log("WARN", f"写 l610_state.json 失败: {exc}")

    def _log(self, level: str, message: str) -> None:
        line = f"[{now_iso()}] [{level}] {message}"
        print(line, flush=True)
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            with LOG_PATH.open("a", encoding="utf-8") as file_obj:
                file_obj.write(line)
                file_obj.write("\n")
        except OSError:
            pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RDK X5 L610 远程监管 Agent V1")
    parser.add_argument("--once", action="store_true", help="执行一轮后退出")
    parser.add_argument("--dry-run", action="store_true", help="只打印请求，不访问云端")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="配置文件路径，默认 dual_link_demo/l610_remote_config.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).expanduser().resolve()
    config = load_config(config_path)
    agent = L610RemoteAgent(
        config,
        config_path=config_path,
        dry_run=bool(args.dry_run),
    )
    if args.once:
        agent.run_once()
    else:
        agent.run_forever()


if __name__ == "__main__":
    main()
