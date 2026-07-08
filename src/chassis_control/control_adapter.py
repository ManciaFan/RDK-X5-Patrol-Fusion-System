"""本地 AP / L610 统一控制适配器。

本文件不重写 STM32 串口协议，也不猜底盘帧格式。
它只复用项目里已经存在并验证过的控制链路：

    /cmd_vel (geometry_msgs/Twist)
        -> sensor_driver/chassis_driver.cpp
        -> STM32 串口协议
        -> 底盘

`chassis_driver.cpp` 负责把 Twist 转成 STM32 串口帧；这里仅发布低速
Twist 和 0 速度停车命令。
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

try:
    import rclpy
    from geometry_msgs.msg import Twist
    from rclpy.node import Node

    ROS2_IMPORT_ERROR = ""
except Exception as exc:  # 未 source ROS2 时仍允许 dashboard 启动
    rclpy = None
    Twist = None  # type: ignore
    Node = object  # type: ignore
    ROS2_IMPORT_ERROR = str(exc)


ALLOWED_ACTIONS = {
    "forward",
    "backward",
    "left",
    "right",
    "stop",
    "emergency_stop",
    "manual_mode",
    "auto_mode",
    "start_patrol",
    "stop_patrol",
    "standby",
}
MOTION_ACTIONS = {"forward", "backward", "left", "right"}
STOP_ACTIONS = {"stop", "emergency_stop", "standby", "stop_patrol"}


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _safe_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class _CmdVelNode(Node):
    def __init__(self, topic: str):
        super().__init__("video_demo_control_adapter")
        self.topic = topic
        self.publisher = self.create_publisher(Twist, topic, 10)

    def subscriber_count(self) -> int:
        try:
            return int(self.count_subscribers(self.topic))
        except Exception:
            return 0

    def publish_twist(self, linear_x: float, angular_z: float) -> None:
        msg = Twist()
        msg.linear.x = float(linear_x)
        msg.angular.z = float(angular_z)
        self.publisher.publish(msg)


class ControlAdapter:
    """统一控制 API，复用 ROS2 /cmd_vel 到 chassis_driver 的旧控制链路。"""

    def __init__(self, base_dir: Path, backend: str = "ros2_cmd_vel"):
        self.base_dir = Path(base_dir)
        self.logs_dir = self.base_dir / "logs"
        self.log_path = self.logs_dir / "control_events.jsonl"
        self.backend = backend
        self.backend_supported = not bool(ROS2_IMPORT_ERROR)
        self.mode = "manual"
        self.motion_timeout_sec = 0.5
        self.max_motion_sec = 0.5
        self.cmd_vel_topic = "/cmd_vel"
        self.default_linear_mps = 0.10
        self.default_angular_radps = 0.55
        self.demo_patrol_interval_sec = 0.2

        self._lock = threading.Lock()
        self._publish_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._watchdog_thread: Optional[threading.Thread] = None
        self._demo_patrol_stop_event = threading.Event()
        self._demo_patrol_thread: Optional[threading.Thread] = None
        self._last_action = ""
        self._last_action_at = 0.0
        self._last_action_at_iso = ""
        self._last_action_source = ""
        self._last_keepalive_at = 0.0
        self._last_result: Dict[str, Any] = {}
        self._motion_active = False
        self._emergency_stop_active = False
        self._demo_patrol_active = False
        self._demo_patrol_linear_x = 0.0
        self._demo_patrol_angular_z = 0.0

        self._ros_node: Optional[_CmdVelNode] = None
        self._owns_ros_context = False
        self._ros_error = ROS2_IMPORT_ERROR

        self.scan_summary = {
            "cmd_vel_found": True,
            "chassis_driver_found": True,
            "safe_web_control_wrapper_found": True,
            "decision": (
                "复用项目已有 ROS2 /cmd_vel -> chassis_driver -> STM32 控制链路；"
                "本适配器不直接写串口协议。"
            ),
        }

    def start(self) -> None:
        self._ensure_ros_node()
        if self._watchdog_thread and self._watchdog_thread.is_alive():
            return
        self._stop_event.clear()
        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop,
            name="control-watchdog",
            daemon=True,
        )
        self._watchdog_thread.start()

    def stop(self) -> None:
        self._stop_demo_patrol_loop()
        self._publish_twist(0.0, 0.0)
        self._stop_event.set()
        thread = self._watchdog_thread
        if thread and thread.is_alive():
            thread.join(timeout=1.0)
        self._watchdog_thread = None
        self._destroy_ros_node()

    def handle(self, action: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        payload = dict(payload or {})
        source = str(payload.get("source") or "local_ap")
        return self.execute_control_action(action, source=source, params=payload)

    def execute_control_action(
        self,
        action: str,
        source: str = "local",
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        params = dict(params or {})
        action = str(action or "").strip()
        source = str(source or "local")
        now = time.monotonic()

        if action not in ALLOWED_ACTIONS:
            result = {
                "ok": False,
                "action": action,
                "error": "unsupported action",
                "backend": self.backend,
            }
            self._record_result(action, source, result, params)
            return result

        if action == "manual_mode":
            self.mode = "manual"
            result = self._result_ok(action, "manual mode enabled")
            self._record_result(action, source, result, params)
            return result
        if action == "auto_mode":
            self.mode = "auto"
            result = self._result_ok(action, "auto mode enabled")
            self._record_result(action, source, result, params)
            return result
        if action == "start_patrol":
            return self._start_demo_patrol(source, params)

        if action == "emergency_stop":
            self._stop_demo_patrol_loop(wait=False)
        elif action in STOP_ACTIONS:
            self._stop_demo_patrol_loop()

        linear_x, angular_z, message = self._map_action_to_twist(action, params)

        if action in MOTION_ACTIONS and self._emergency_stop_active:
            result = {
                "ok": False,
                "action": action,
                "backend": self.backend,
                "error": "emergency stop active",
                "message": "急停状态下拒绝运动指令；请先人工确认后发送 stop 解除运动保持。",
            }
            self._record_result(action, source, result, params)
            return result

        ok, error, subscribers = self._publish_twist(linear_x, angular_z)
        if ok:
            with self._lock:
                self._last_action = action
                self._last_action_at = now
                if action in MOTION_ACTIONS:
                    self._last_keepalive_at = now
                    self._motion_active = True
                if action in STOP_ACTIONS:
                    self._motion_active = False
                    self._demo_patrol_active = False
                if action == "emergency_stop":
                    self._emergency_stop_active = True
                    self.mode = "emergency_stop"
                elif action in {"stop", "standby", "stop_patrol"}:
                    self._emergency_stop_active = False
                if action == "standby":
                    self.mode = "standby"
                elif action in {"stop", "stop_patrol"}:
                    self.mode = "manual"

            if action == "stop_patrol":
                message = "demo patrol stopped"
            result = self._result_ok(
                action,
                message,
                subscribers=subscribers,
                linear_x=linear_x,
                angular_z=angular_z,
            )
        else:
            result = {
                "ok": False,
                "action": action,
                "backend": self.backend,
                "error": error,
                "message": error,
                "subscribers": subscribers,
            }

        self._record_result(action, source, result, params)
        return result

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "backend": self.backend,
                "backend_supported": self.backend_supported,
                "mode": self.mode,
                "cmd_vel_topic": self.cmd_vel_topic,
                "cmd_vel_subscribers": self._subscriber_count(),
                "last_action": self._last_action,
                "last_action_source": self._last_action_source,
                "last_action_at": self._last_action_at_iso,
                "last_action_age_ms": (
                    int((time.monotonic() - self._last_action_at) * 1000)
                    if self._last_action_at
                    else None
                ),
                "motion_active": self._motion_active,
                "demo_patrol_active": self._demo_patrol_active,
                "demo_patrol_interval_ms": int(self.demo_patrol_interval_sec * 1000),
                "demo_patrol_cmd_vel": {
                    "linear_x": round(self._demo_patrol_linear_x, 4),
                    "angular_z": round(self._demo_patrol_angular_z, 4),
                },
                "emergency_stop_active": self._emergency_stop_active,
                "last_result": dict(self._last_result),
                "motion_timeout_ms": int(self.motion_timeout_sec * 1000),
                "max_motion_ms": int(self.max_motion_sec * 1000),
                "ros_error": self._ros_error,
                "scan_summary": dict(self.scan_summary),
            }

    def _map_action_to_twist(
        self,
        action: str,
        params: Dict[str, Any],
    ) -> Tuple[float, float, str]:
        linear = abs(_safe_float(params.get("linear_mps"), self.default_linear_mps))
        angular = abs(_safe_float(params.get("angular_radps"), self.default_angular_radps))
        linear = min(linear, 0.18)
        angular = min(angular, 0.8)

        if action == "forward":
            return linear, 0.0, "forward via /cmd_vel"
        if action == "backward":
            return -linear, 0.0, "backward via /cmd_vel"
        if action == "left":
            return 0.0, -angular, "left turn via /cmd_vel"
        if action == "right":
            return 0.0, angular, "right turn via /cmd_vel"
        if action == "emergency_stop":
            return 0.0, 0.0, "emergency stop -> zero /cmd_vel"
        if action == "standby":
            return 0.0, 0.0, "standby -> zero /cmd_vel and standby state"
        if action == "stop_patrol":
            return 0.0, 0.0, "stop_patrol -> zero /cmd_vel"
        return 0.0, 0.0, "stop -> zero /cmd_vel"

    def _start_demo_patrol(
        self,
        source: str,
        params: Dict[str, Any],
    ) -> Dict[str, Any]:
        with self._lock:
            emergency_active = self._emergency_stop_active
        if emergency_active:
            result = {
                "ok": False,
                "action": "start_patrol",
                "backend": self.backend,
                "error": "emergency stop active",
                "message": "急停状态下拒绝启动 demo patrol；请人工确认后先发送 stop。",
            }
            self._record_result("start_patrol", source, result, params)
            return result

        self._stop_demo_patrol_loop()
        linear_x, angular_z, _ = self._map_action_to_twist("forward", params)
        angular_z = 0.0

        ok, error, subscribers = self._publish_twist(linear_x, angular_z)
        if not ok:
            result = {
                "ok": False,
                "action": "start_patrol",
                "backend": self.backend,
                "error": error,
                "message": error,
                "subscribers": subscribers,
            }
            self._record_result("start_patrol", source, result, params)
            return result

        now = time.monotonic()
        self._demo_patrol_stop_event.clear()
        with self._lock:
            self.mode = "demo_patrol"
            self._motion_active = True
            self._demo_patrol_active = True
            self._demo_patrol_linear_x = linear_x
            self._demo_patrol_angular_z = angular_z
            self._last_keepalive_at = now

        self._demo_patrol_thread = threading.Thread(
            target=self._demo_patrol_loop,
            args=(linear_x, angular_z),
            name="demo-patrol-cmd-vel",
            daemon=True,
        )
        self._demo_patrol_thread.start()

        result = {
            "ok": True,
            "action": "start_patrol",
            "backend": self.backend,
            "mode": "demo_patrol",
            "message": "demo patrol started by low speed forward cmd_vel",
            "subscribers": subscribers,
            "cmd_vel": {
                "linear_x": round(float(linear_x), 4),
                "angular_z": round(float(angular_z), 4),
            },
            "interval_ms": int(self.demo_patrol_interval_sec * 1000),
        }
        self._record_result("start_patrol", source, result, params)
        return result

    def _stop_demo_patrol_loop(self, wait: bool = True) -> None:
        self._demo_patrol_stop_event.set()
        thread = self._demo_patrol_thread
        if (
            wait
            and thread
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=0.7)
            self._demo_patrol_thread = None
        elif not thread or not thread.is_alive():
            self._demo_patrol_thread = None
        with self._lock:
            self._demo_patrol_active = False
            self._demo_patrol_linear_x = 0.0
            self._demo_patrol_angular_z = 0.0

    def _demo_patrol_loop(self, linear_x: float, angular_z: float) -> None:
        while not self._demo_patrol_stop_event.wait(self.demo_patrol_interval_sec):
            with self._lock:
                should_continue = (
                    self._demo_patrol_active and not self._emergency_stop_active
                )
            if not should_continue:
                break

            ok, error, subscribers = self._publish_twist(linear_x, angular_z)
            now = time.monotonic()
            if ok:
                with self._lock:
                    if self._demo_patrol_active:
                        self._last_keepalive_at = now
                        self._motion_active = True
            else:
                result = {
                    "ok": False,
                    "action": "demo_patrol_keepalive",
                    "backend": self.backend,
                    "error": error,
                    "message": error,
                    "subscribers": subscribers,
                }
                self._log_event(
                    "demo_patrol_keepalive",
                    "demo_patrol",
                    result,
                    {},
                )

    def _ensure_ros_node(self) -> bool:
        if self._ros_node is not None:
            return True
        if rclpy is None or Twist is None:
            self._ros_error = ROS2_IMPORT_ERROR or "ROS2 import failed"
            self.backend_supported = False
            return False
        try:
            if not rclpy.ok():
                rclpy.init()
                self._owns_ros_context = True
            self._ros_node = _CmdVelNode(self.cmd_vel_topic)
            self.backend_supported = True
            self._ros_error = ""
            return True
        except Exception as exc:
            self._ros_error = str(exc)
            self.backend_supported = False
            self._ros_node = None
            return False

    def _destroy_ros_node(self) -> None:
        try:
            if self._ros_node is not None:
                self._ros_node.destroy_node()
        except Exception:
            pass
        self._ros_node = None
        try:
            if self._owns_ros_context and rclpy is not None and rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass
        self._owns_ros_context = False

    def _publish_twist(self, linear_x: float, angular_z: float) -> Tuple[bool, str, int]:
        if not self._ensure_ros_node() or self._ros_node is None:
            return False, self._ros_error or "ROS2 /cmd_vel backend unavailable", 0
        with self._publish_lock:
            subscribers = self._subscriber_count()
            if subscribers <= 0:
                return False, "no /cmd_vel subscriber; chassis_driver is not running", subscribers
            try:
                self._ros_node.publish_twist(linear_x, angular_z)
                return True, "", subscribers
            except Exception as exc:
                self._ros_error = str(exc)
                return False, f"publish /cmd_vel failed: {exc}", subscribers

    def _subscriber_count(self) -> int:
        node = self._ros_node
        if node is None:
            return 0
        return node.subscriber_count()

    def _watchdog_loop(self) -> None:
        while not self._stop_event.wait(0.05):
            should_stop = False
            with self._lock:
                if (
                    self._motion_active
                    and self._last_keepalive_at
                    and time.monotonic() - self._last_keepalive_at
                    > self.motion_timeout_sec
                ):
                    self._motion_active = False
                    should_stop = True
            if should_stop:
                ok, error, subscribers = self._publish_twist(0.0, 0.0)
                result = {
                    "ok": ok,
                    "action": "auto_stop_timeout",
                    "backend": self.backend,
                    "message": "motion keepalive timeout -> zero /cmd_vel",
                    "subscribers": subscribers,
                }
                if not ok:
                    result["error"] = error
                self._log_event("auto_stop_timeout", "watchdog", result, {})

    def _result_ok(
        self,
        action: str,
        message: str,
        *,
        subscribers: Optional[int] = None,
        linear_x: Optional[float] = None,
        angular_z: Optional[float] = None,
    ) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "ok": True,
            "action": action,
            "backend": self.backend,
            "message": message,
        }
        if subscribers is not None:
            result["subscribers"] = subscribers
        if linear_x is not None or angular_z is not None:
            result["cmd_vel"] = {
                "linear_x": round(float(linear_x or 0.0), 4),
                "angular_z": round(float(angular_z or 0.0), 4),
            }
        return result

    def _record_result(
        self,
        action: str,
        source: str,
        result: Dict[str, Any],
        payload: Dict[str, Any],
    ) -> None:
        timestamp = _now_iso()
        with self._lock:
            self._last_result = dict(result)
            if action:
                self._last_action = action
                self._last_action_at = time.monotonic()
                self._last_action_at_iso = timestamp
                self._last_action_source = source
        self._log_event(action, source, result, payload)

    def _log_event(
        self,
        action: str,
        source: str,
        result: Dict[str, Any],
        payload: Dict[str, Any],
    ) -> None:
        event = {
            "timestamp": _now_iso(),
            "source": source,
            "action": action,
            "result": result,
            "payload": {
                key: value
                for key, value in payload.items()
                if key not in {"password", "token", "secret"}
            },
        }
        try:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as file_obj:
                file_obj.write(json.dumps(event, ensure_ascii=False) + "\n")
        except OSError:
            pass


_DEFAULT_ADAPTER: Optional[ControlAdapter] = None


def execute_control_action(
    action: str,
    source: str = "local",
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """模块级入口，供测试或其它脚本直接复用。"""

    global _DEFAULT_ADAPTER
    if _DEFAULT_ADAPTER is None:
        _DEFAULT_ADAPTER = ControlAdapter(Path(__file__).resolve().parent)
        _DEFAULT_ADAPTER.start()
    return _DEFAULT_ADAPTER.execute_control_action(
        action,
        source=source,
        params=params,
    )
