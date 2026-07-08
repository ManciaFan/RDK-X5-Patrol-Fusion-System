"""RDK X5 摄像头采集：后台读取并只保留最新一帧。"""

from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from datetime import datetime
from typing import Any, Dict, Optional, Tuple, Union

import cv2


CameraSource = Union[str, int]
PREFERRED_CAMERA_NAMES = ("USB 2.0 Camera", "GENERAL WEBCAM", "RgbCam")
DEFAULT_FALLBACK_DEVICES = (
    "/dev/RgbCam",
    "/dev/video0",
    "/dev/video1",
    "/dev/video2",
    "/dev/video3",
)


class CameraCapture:
    """使用独立线程采集摄像头，避免网络请求阻塞采集。"""

    def __init__(self, config: Dict[str, Any]):
        self.config = dict(config)
        self.fallback_devices = list(self.config.get("fallback_devices", []))
        self.camera_index = int(self.config.get("camera_index", 0))
        self.capture_width = int(self.config.get("capture_width", 640))
        self.capture_height = int(self.config.get("capture_height", 480))
        self.stream_width = int(self.config.get("stream_width", 640))
        self.stream_height = int(self.config.get("stream_height", 360))
        self.target_fps = float(self.config.get("fps", 10))
        self.low_latency = bool(self.config.get("low_latency", True))

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._capture: Optional[cv2.VideoCapture] = None
        self._latest_frame = None

        self._running = False
        self._opened = False
        self._source: Optional[CameraSource] = None
        self.active_device = ""
        self._measured_fps = 0.0
        self._actual_width = 0
        self._actual_height = 0
        self._message = "not started"
        self._error = ""

    @staticmethod
    def _log(message: str) -> None:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] [CameraCapture] {message}", flush=True)

    def _scan_v4l2_devices(self) -> list[str]:
        """扫描 V4L2 设备，并按目标摄像头名称的优先级排序。"""
        try:
            result = subprocess.run(
                ["v4l2-ctl", "--list-devices"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
        except FileNotFoundError:
            self._log("未找到 v4l2-ctl，将使用配置中的回退设备")
            return []
        except (subprocess.SubprocessError, OSError) as exc:
            self._log(f"v4l2-ctl 扫描失败：{exc}")
            return []

        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip()
            self._log(
                f"v4l2-ctl 扫描失败：{detail or f'返回码 {result.returncode}'}"
            )
            return []

        blocks = re.split(r"\n\s*\n", result.stdout.strip())
        matched_devices: list[str] = []
        for target_name in PREFERRED_CAMERA_NAMES:
            for block in blocks:
                if target_name.lower() not in block.lower():
                    continue
                devices = re.findall(r"/dev/video\d+", block)
                if devices:
                    self._log(
                        f"v4l2-ctl 匹配 {target_name}：{', '.join(devices)}"
                    )
                for device in devices:
                    if device not in matched_devices:
                        matched_devices.append(device)

        if not matched_devices:
            self._log("v4l2-ctl 未匹配到 USB 2.0 Camera、GENERAL WEBCAM 或 RgbCam")
        return matched_devices

    def _candidate_sources(self) -> list[CameraSource]:
        """依次使用扫描结果、回退路径，最后尝试 camera_index。"""
        candidates: list[CameraSource] = []
        sources: list[CameraSource] = [
            *self._scan_v4l2_devices(),
            *self.fallback_devices,
            *DEFAULT_FALLBACK_DEVICES,
            self.camera_index,
        ]
        for source in sources:
            if source not in candidates:
                candidates.append(source)
        return candidates

    def _create_capture(
        self,
        source: CameraSource,
        backend: Optional[int],
    ) -> cv2.VideoCapture:
        if backend is None:
            return cv2.VideoCapture(source)
        return cv2.VideoCapture(source, backend)

    def _try_device(
        self,
        source: CameraSource,
    ) -> Tuple[Optional[cv2.VideoCapture], Optional[Any]]:
        """按 V4L2/默认后端和 MJPG/YUYV 顺序验证一个设备。"""
        source_text = str(source)
        if isinstance(source, str) and source.startswith("/dev/"):
            if not os.path.exists(source):
                self._log(
                    f"设备尝试：path={source_text}, opened=False, frame=False "
                    "(设备不存在)"
                )
                return None, None

        backends = (("CAP_V4L2", cv2.CAP_V4L2), ("CAP_ANY", None))
        fourcc_options = ("MJPG", "YUYV")

        for backend_name, backend in backends:
            for fourcc_name in fourcc_options:
                if self._stop_event.is_set():
                    return None, None

                capture = None
                opened = False
                got_frame = False
                try:
                    self._log(
                        f"开始尝试设备：path={source_text}, "
                        f"backend={backend_name}, fourcc={fourcc_name}"
                    )
                    capture = self._create_capture(source, backend)
                    opened = bool(capture.isOpened())
                    if not opened:
                        self._log(
                            f"设备尝试：path={source_text}, backend={backend_name}, "
                            f"fourcc={fourcc_name}, opened=False, frame=False"
                        )
                        capture.release()
                        continue

                    fourcc_set = bool(
                        capture.set(
                            cv2.CAP_PROP_FOURCC,
                            cv2.VideoWriter_fourcc(*fourcc_name),
                        )
                    )
                    if not fourcc_set:
                        next_fourcc = "YUYV" if fourcc_name == "MJPG" else "none"
                        self._log(
                            f"设备尝试：path={source_text}, backend={backend_name}, "
                            f"fourcc={fourcc_name}, opened=True, frame=False "
                            f"({fourcc_name} 设置失败，next={next_fourcc})"
                        )
                        capture.release()
                        self._stop_event.wait(0.05)
                        continue

                    width_set = bool(
                        capture.set(
                            cv2.CAP_PROP_FRAME_WIDTH,
                            self.capture_width,
                        )
                    )
                    height_set = bool(
                        capture.set(
                            cv2.CAP_PROP_FRAME_HEIGHT,
                            self.capture_height,
                        )
                    )
                    capture.set(cv2.CAP_PROP_FPS, self.target_fps)
                    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    self._log(
                        f"设备参数：path={source_text}, "
                        f"resolution={self.capture_width}x{self.capture_height}, "
                        f"width_set={width_set}, height_set={height_set}, "
                        f"fourcc={fourcc_name}, fourcc_set={fourcc_set}"
                    )

                    frame = None
                    for _ in range(3):
                        if self._stop_event.is_set():
                            break
                        ok, candidate_frame = capture.read()
                        if ok and candidate_frame is not None:
                            frame = candidate_frame
                            got_frame = True
                            break
                        self._stop_event.wait(0.08)

                    self._log(
                        f"设备尝试：path={source_text}, backend={backend_name}, "
                        f"fourcc={fourcc_name}, opened=True, frame={got_frame}"
                    )
                    if got_frame:
                        return capture, frame
                except Exception as exc:
                    self._log(
                        f"设备尝试异常：path={source_text}, "
                        f"backend={backend_name}, fourcc={fourcc_name}, "
                        f"opened={opened}, frame={got_frame}, error={exc}"
                    )

                if capture is not None:
                    capture.release()
                self._stop_event.wait(0.05)

        return None, None

    def _open_camera(
        self,
        excluded_sources: Optional[set[CameraSource]] = None,
    ) -> Tuple[
        Optional[cv2.VideoCapture],
        Optional[CameraSource],
        Optional[Any],
    ]:
        excluded_sources = excluded_sources or set()
        for source in self._candidate_sources():
            if source in excluded_sources:
                continue
            if self._stop_event.is_set():
                break

            capture, first_frame = self._try_device(source)
            if capture is not None and first_frame is not None:
                self._log(f"摄像头可用：{source}")
                return capture, source, first_frame

        return None, None, None

    def _set_error(self, message: str) -> None:
        with self._lock:
            self._opened = False
            self._source = None
            self.active_device = ""
            self._latest_frame = None
            self._measured_fps = 0.0
            self._actual_width = 0
            self._actual_height = 0
            self._message = message
            self._error = message

    def _capture_loop(self) -> None:
        with self._lock:
            self._running = True
            self._message = "starting"

        failed_sources: set[CameraSource] = set()
        try:
            while not self._stop_event.is_set():
                capture, source, first_frame = self._open_camera(failed_sources)
                if capture is None:
                    message = "no available camera; retrying"
                    self._set_error(message)
                    self._log(message)
                    failed_sources.clear()
                    self._stop_event.wait(2.0)
                    continue

                self._capture = capture
                with self._lock:
                    self._source = source
                    self.active_device = str(source)
                    self._latest_frame = first_frame
                    self._opened = True
                    if first_frame is not None:
                        self._actual_height, self._actual_width = first_frame.shape[:2]
                    self._message = "running"
                    self._error = ""

                frame_count = 1
                fps_window_start = time.monotonic()

                while not self._stop_event.is_set():
                    try:
                        ok, frame = capture.read()
                    except Exception as exc:
                        ok, frame = False, None
                        self._log(f"读取摄像头 {source} 时出错：{exc}")

                    if not ok or frame is None:
                        message = f"camera read failed: {source}; retrying"
                        self._set_error(message)
                        self._log(message)
                        if source is not None:
                            failed_sources.add(source)
                        break

                    failed_sources.clear()
                    now = time.monotonic()
                    frame_count += 1
                    elapsed = now - fps_window_start

                    with self._lock:
                        # 直接替换引用，只保留最新一帧，不建立帧队列。
                        self._latest_frame = frame
                        self._opened = True
                        self._actual_height, self._actual_width = frame.shape[:2]
                        self._message = "running"
                        self._error = ""
                        if elapsed >= 1.0:
                            self._measured_fps = frame_count / elapsed

                    if elapsed >= 1.0:
                        frame_count = 0
                        fps_window_start = now

                capture.release()
                if self._capture is capture:
                    self._capture = None

                if not self._stop_event.is_set():
                    self._stop_event.wait(0.2)
        finally:
            capture = self._capture
            if capture is not None:
                capture.release()
                self._capture = None

            with self._lock:
                self._running = False
                self._opened = False
                self._source = None
                self.active_device = ""
                self._message = "stopped" if self._stop_event.is_set() else "capture ended"
            self._log("摄像头采集线程已退出")

    def start(self) -> "CameraCapture":
        """启动后台采集线程；重复调用不会创建多个线程。"""
        if self._thread is not None and self._thread.is_alive():
            return self

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="camera-capture",
            daemon=True,
        )
        self._thread.start()
        self._log("摄像头采集线程已启动")
        return self

    def stop(self) -> None:
        """停止采集并释放摄像头。"""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

            # 某些摄像头驱动会让 read() 阻塞，释放设备可帮助线程退出。
            if thread.is_alive() and self._capture is not None:
                self._capture.release()
                thread.join(timeout=1.0)

        self._thread = None
        with self._lock:
            self._running = False
            self._opened = False
            self._source = None
            self.active_device = ""
            self._latest_frame = None
            self._actual_width = 0
            self._actual_height = 0
            self._message = "stopped"
        self._log("摄像头已停止")

    def get_frame(self):
        """立即返回最新 BGR 帧的只读引用；尚无图像时返回 None。"""
        with self._lock:
            return self._latest_frame

    def is_opened(self) -> bool:
        with self._lock:
            return self._opened

    def get_status(self) -> Dict[str, Any]:
        """返回适合页面和 API 使用的采集状态快照。"""
        with self._lock:
            return {
                "running": self._running,
                "camera_opened": self._opened,
                "source": str(self._source) if self._source is not None else "",
                "active_device": self.active_device,
                "capture_width": self.capture_width,
                "capture_height": self.capture_height,
                "actual_width": self._actual_width,
                "actual_height": self._actual_height,
                "stream_width": self.stream_width,
                "stream_height": self.stream_height,
                "fps": round(self._measured_fps, 1),
                "width": self._actual_width or self.capture_width,
                "height": self._actual_height or self.capture_height,
                "message": self._message,
                "error": self._error,
                "error_message": self._error,
            }
