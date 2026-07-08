"""ROS2 LaserScan 后台读取与按预测角度查询距离。"""

from __future__ import annotations

import math
import statistics
import threading
import time
from datetime import datetime
from typing import Any, Optional

try:
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan

    ROS2_IMPORT_ERROR = ""
except Exception as exc:  # 未 source ROS2 时仍允许图传运行
    rclpy = None
    SingleThreadedExecutor = None
    Node = object
    qos_profile_sensor_data = None
    LaserScan = Any
    ROS2_IMPORT_ERROR = str(exc)


class _LaserScanNode(Node):
    """仅订阅 LaserScan，不创建任何发布器。"""

    def __init__(self, owner: "LidarReader"):
        super().__init__("video_demo_lidar_reader")
        self._owner = owner
        self._subscription = self.create_subscription(
            LaserScan,
            owner.scan_topic,
            self._callback,
            qos_profile_sensor_data,
        )
        self.get_logger().info(f"只读订阅雷达话题：{owner.scan_topic}")

    def _callback(self, message: LaserScan) -> None:
        self._owner._store_scan(message)


class LidarReader:
    """独立线程 spin，只保存最新扫描，并提供非阻塞角度窗口查询。"""

    def __init__(self, config: dict[str, Any]):
        self.enabled = bool(config.get("enable_lidar_distance", False))
        self.scan_topic = str(config.get("lidar_scan_topic", "/scan"))
        self.valid_min_m = float(config.get("lidar_valid_min_m", 0.15))
        self.valid_max_m = float(config.get("lidar_valid_max_m", 5.0))
        self.cluster_gap_m = float(config.get("lidar_cluster_gap_m", 0.25))
        self.min_points = max(1, int(config.get("lidar_min_points", 2)))

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._latest_scan = None
        self._latest_points: list[dict[str, float]] = []
        self._last_update_monotonic = 0.0
        self._angle_increment_deg = 1.0
        self._scan_count = 0
        self._running = False
        self._node = None
        self._executor = None
        self._owns_ros_context = False
        self._error_message = ROS2_IMPORT_ERROR if self.enabled else ""
        self._message = (
            "off"
            if not self.enabled
            else "ROS2 import error"
            if ROS2_IMPORT_ERROR
            else "not started"
        )

    @staticmethod
    def _log(message: str) -> None:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] [LidarReader] {message}", flush=True)

    def _scan_to_points(self, scan) -> tuple[list[dict[str, float]], float]:
        if scan is None:
            return [], 1.0
        scan_min = float(getattr(scan, "range_min", 0.0))
        scan_max = float(getattr(scan, "range_max", math.inf))
        lower = max(self.valid_min_m, scan_min)
        upper = min(self.valid_max_m, scan_max)
        angle_increment = float(getattr(scan, "angle_increment", 0.0))
        increment_deg = abs(math.degrees(angle_increment)) or 1.0
        angle_min = float(getattr(scan, "angle_min", 0.0))

        points = []
        for index, raw_distance in enumerate(scan.ranges):
            try:
                distance = float(raw_distance)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(distance) or not lower <= distance <= upper:
                continue
            angle = math.degrees(angle_min + index * angle_increment)
            angle = (angle + 180.0) % 360.0 - 180.0
            points.append(
                {
                    "angle_deg": round(angle, 6),
                    "distance_m": distance,
                }
            )
        return points, increment_deg

    def _store_scan(self, scan) -> None:
        try:
            points, increment_deg = self._scan_to_points(scan)
        except Exception as exc:
            with self._lock:
                self._error_message = f"scan parse error: {exc}"
                self._message = "scan parse error"
            return
        with self._lock:
            self._latest_scan = scan
            self._latest_points = points
            self._angle_increment_deg = increment_deg
            self._last_update_monotonic = time.monotonic()
            self._scan_count += 1
            self._error_message = ""
            self._message = "receiving scan"

    def _spin(self) -> None:
        if rclpy is None:
            self._log(f"ROS2 导入失败：{ROS2_IMPORT_ERROR}")
            return
        with self._lock:
            self._running = True
            self._message = f"waiting for {self.scan_topic}"
        try:
            if not rclpy.ok():
                rclpy.init()
                self._owns_ros_context = True
            self._node = _LaserScanNode(self)
            self._executor = SingleThreadedExecutor()
            self._executor.add_node(self._node)
            self._log(f"等待雷达数据：{self.scan_topic}")
            while not self._stop_event.is_set() and rclpy.ok():
                self._executor.spin_once(timeout_sec=0.1)
        except Exception as exc:
            shutting_down = self._stop_event.is_set() or (
                rclpy is not None and not rclpy.ok()
            )
            if not shutting_down:
                with self._lock:
                    self._error_message = str(exc)
                    self._message = "ROS2 subscriber error"
                self._log(f"订阅异常：{exc}")
        finally:
            try:
                if self._executor is not None and self._node is not None:
                    self._executor.remove_node(self._node)
                if self._executor is not None:
                    self._executor.shutdown(timeout_sec=0.2)
                if self._node is not None:
                    self._node.destroy_node()
                if (
                    self._owns_ros_context
                    and rclpy is not None
                    and rclpy.ok()
                ):
                    rclpy.shutdown()
            except Exception as exc:
                self._log(f"ROS2 清理异常：{exc}")
            with self._lock:
                self._running = False
                if not self._error_message:
                    self._message = "stopped"

    def start(self) -> "LidarReader":
        if not self.enabled or rclpy is None:
            return self
        if self._thread is None or not self._thread.is_alive():
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._spin,
                name="video-lidar-reader",
                daemon=True,
            )
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._thread = None

    def get_latest_scan(self):
        with self._lock:
            return self._latest_scan

    def get_points(self) -> list[dict[str, float]]:
        with self._lock:
            return [dict(point) for point in self._latest_points]

    @staticmethod
    def _angle_difference(left: float, right: float) -> float:
        return (left - right + 180.0) % 360.0 - 180.0

    def query_distance_by_angle(
        self,
        angle_deg: float,
        window_deg: float,
    ) -> dict[str, Any]:
        """在角度窗口内按距离连续性聚类，返回最近的可靠簇中位数。"""
        try:
            target_angle = float(angle_deg)
            window = abs(float(window_deg))
        except (TypeError, ValueError):
            return {"matched": False, "message": "invalid target angle"}
        if not math.isfinite(target_angle) or not math.isfinite(window):
            return {"matched": False, "message": "invalid target angle"}
        if not self.enabled:
            return {"matched": False, "message": "lidar distance disabled"}

        with self._lock:
            points = [dict(point) for point in self._latest_points]
            updated_at = self._last_update_monotonic
            increment_deg = self._angle_increment_deg
        if not updated_at or time.monotonic() - updated_at >= 2.0:
            return {"matched": False, "message": "no recent lidar scan"}

        candidates = sorted(
            (
                point
                for point in points
                if abs(
                    self._angle_difference(
                        float(point["angle_deg"]),
                        target_angle,
                    )
                )
                <= window
            ),
            key=lambda point: self._angle_difference(
                float(point["angle_deg"]),
                target_angle,
            ),
        )
        if len(candidates) < self.min_points:
            return {
                "matched": False,
                "message": "no valid lidar points",
                "target_angle_deg": round(target_angle, 3),
                "point_count": len(candidates),
                "window_deg": window,
            }

        clusters: list[list[dict[str, float]]] = []
        current = [candidates[0]]
        max_angle_gap = max(1.0, increment_deg * 2.5)
        for point in candidates[1:]:
            previous = current[-1]
            angle_gap = abs(
                self._angle_difference(
                    float(point["angle_deg"]),
                    float(previous["angle_deg"]),
                )
            )
            distance_gap = abs(
                float(point["distance_m"])
                - float(previous["distance_m"])
            )
            if angle_gap <= max_angle_gap and distance_gap <= self.cluster_gap_m:
                current.append(point)
            else:
                clusters.append(current)
                current = [point]
        clusters.append(current)

        eligible = [
            cluster for cluster in clusters if len(cluster) >= self.min_points
        ]
        if not eligible:
            return {
                "matched": False,
                "message": "no lidar cluster has enough points",
                "target_angle_deg": round(target_angle, 3),
                "point_count": len(candidates),
                "window_deg": window,
            }

        # 先选中位距离最近的可靠簇；用中位数抑制残留的单点噪声。
        cluster = min(
            eligible,
            key=lambda group: statistics.median(
                float(point["distance_m"]) for point in group
            ),
        )
        distance = statistics.median(
            float(point["distance_m"]) for point in cluster
        )
        matched_angle = statistics.median(
            float(point["angle_deg"]) for point in cluster
        )
        return {
            "matched": True,
            "distance_m": round(distance, 3),
            "target_angle_deg": round(target_angle, 3),
            "matched_angle_deg": round(matched_angle, 3),
            "point_count": len(cluster),
            "window_deg": window,
            "message": "",
        }

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            age_ms = (
                (time.monotonic() - self._last_update_monotonic) * 1000.0
                if self._last_update_monotonic
                else None
            )
            scan_received = self._latest_scan is not None
            valid_points = len(self._latest_points)
            running = self._running
            message = self._message
            error = self._error_message
            scan_count = self._scan_count
        lidar_ok = bool(
            self.enabled
            and scan_received
            and age_ms is not None
            and age_ms < 2000.0
            and not error
        )
        return {
            "ok": lidar_ok,
            "enabled": self.enabled,
            "running": running,
            "scan_topic": self.scan_topic,
            "scan_received": scan_received,
            "valid_points": valid_points,
            "last_update_age_ms": (
                round(age_ms, 1) if age_ms is not None else None
            ),
            "scan_count": scan_count,
            "valid_min_m": self.valid_min_m,
            "valid_max_m": self.valid_max_m,
            "cluster_gap_m": self.cluster_gap_m,
            "min_points": self.min_points,
            "message": message,
            "error_message": error,
        }
