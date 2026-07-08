"""异步 BPU YOLO 检测器：只处理最新帧，不阻塞视频流。"""

from __future__ import annotations

import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


PROJECT_ROOT = Path(__file__).resolve().parent.parent
# red.bin 是热成像模型，不能作为 RGB YOLO 的自动回退模型。
MODEL_FALLBACK_NAMES = ("yolo11n.bin", "best.bin")
PYTHON_VERSION = f"{sys.version_info.major}.{sys.version_info.minor}"
RDK_SYSTEM_SITE_PATHS = (
    Path(f"/usr/local/lib/python{PYTHON_VERSION}/dist-packages"),
    Path("/usr/lib/python3/dist-packages"),
    Path(f"/usr/lib/python{PYTHON_VERSION}/dist-packages"),
)


class YOLODetector:
    """在线程中复用项目 BPU_YOLO，并以单帧槽位丢弃旧帧。"""

    def __init__(self, config: Dict[str, Any]):
        self.config = dict(config)
        self.enabled = bool(self.config.get("enable_yolo", False))
        self.model_name = str(self.config.get("yolo_model_name", "yolo11n"))
        self.infer_interval = max(
            0.01,
            float(self.config.get("yolo_infer_interval", 0.5)),
        )
        self.conf_threshold = float(
            self.config.get("yolo_conf_threshold", 0.35)
        )
        self.draw_all_classes_debug = bool(
            self.config.get("draw_all_classes_debug", False)
        )
        self.target_classes = {
            str(name).strip().lower()
            for name in self.config.get("yolo_target_classes", ["person"])
            if str(name).strip()
        }
        configured_path = str(
            self.config.get(
                "yolo_model_path",
                PROJECT_ROOT / "yolo11n.bin",
            )
        )
        self.configured_model_path = configured_path
        self.model_path = str(self._resolve_model_path(configured_path))

        self._lock = threading.Lock()
        self._frame_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._model = None
        self._quantized_output = False
        self._output_scale = 1.0
        self._pending_frame = None
        self._detections: List[Dict[str, Any]] = []
        self._inference_busy = False

        self._running = False
        self._model_loaded = False
        self._infer_fps = 0.0
        self._last_count = 0
        self._error = ""
        self._message = "off" if not self.enabled else "not started"

    @staticmethod
    def _log(message: str) -> None:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] [YOLODetector] {message}", flush=True)

    @staticmethod
    def _resolve_model_path(configured_path: str) -> Path:
        path = Path(configured_path).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if path.is_file():
            return path.resolve()

        for name in MODEL_FALLBACK_NAMES:
            fallback = PROJECT_ROOT / name
            if fallback.is_file():
                return fallback.resolve()

        other_models = sorted(
            model
            for model in PROJECT_ROOT.glob("*.bin")
            if model.name.lower() != "red.bin"
        )
        if other_models:
            return other_models[0].resolve()
        return path.resolve()

    def _set_error(self, message: str) -> None:
        with self._lock:
            self._error = message
            self._message = "error"
            self._model_loaded = False
            self._pending_frame = None
            self._inference_busy = False
            self._detections = []
            self._last_count = 0
        self._log(f"ERROR: {message}")

    def _load_model(self) -> bool:
        self._log(f"模型路径：{self.model_path}")
        configured_path = Path(self.configured_model_path).expanduser()
        if not configured_path.is_absolute():
            configured_path = PROJECT_ROOT / configured_path
        if self.model_path != str(configured_path.resolve()):
            self._log(
                f"配置模型不可用，自动选择现有模型：{self.model_path}"
            )

        if not Path(self.model_path).is_file():
            self._set_error(f"模型文件不存在：{self.model_path}")
            return False

        try:
            project_root_text = str(PROJECT_ROOT)
            if project_root_text not in sys.path:
                sys.path.insert(0, project_root_text)

            import numpy as np

            if int(np.__version__.split(".", 1)[0]) >= 2:
                raise RuntimeError(
                    f"当前 NumPy {np.__version__} 与 RDK hobot_dnn 不兼容；"
                    "请退出 venv 后用系统 python3 mjpeg_server.py"
                )

            # 普通 venv 默认看不到 RDK 镜像自带的 hobot_dnn。
            for system_site_path in RDK_SYSTEM_SITE_PATHS:
                path_text = str(system_site_path)
                if system_site_path.is_dir() and path_text not in sys.path:
                    sys.path.append(path_text)

            # 延迟导入，缺少 RDK BPU 运行库时不会影响 Flask 和摄像头图传。
            from bpu_infer import BPU_YOLO

            model = BPU_YOLO(
                self.model_path,
                conf_thres=self.conf_threshold,
            )
            output_properties = model.model.outputs[0].properties
            output_dtype = str(output_properties.dtype).lower()
            output_scale_data = np.asarray(
                output_properties.scale_data,
                dtype=np.float32,
            )
            quantized_output = (
                not output_dtype.startswith("float")
                and output_scale_data.size > 0
            )
            output_scale = (
                float(output_scale_data.reshape(-1)[0])
                if quantized_output
                else 1.0
            )
        except Exception as exc:
            self._set_error(f"模型加载失败：{exc}")
            return False

        with self._lock:
            self._model = model
            self._quantized_output = quantized_output
            self._output_scale = output_scale
            self._model_loaded = True
            self._error = ""
            self._message = "running"
        self._log(f"模型加载成功：{self.model_path}")
        if quantized_output:
            self._log(
                f"启用量化输出反量化：dtype={output_dtype}, "
                f"scale={output_scale:.8f}"
            )
        return True

    def _target_class_ids(self) -> Optional[List[int]]:
        if self.draw_all_classes_debug or not self.target_classes:
            return None

        names = getattr(self._model, "names", {})
        class_ids = [
            int(class_id)
            for class_id, name in names.items()
            if str(name).strip().lower() in self.target_classes
        ]
        return class_ids

    def _predict_frame(self, frame) -> Any:
        """调用现有封装；对该 int16 BPU 模型补充缺失的反量化步骤。"""
        if not self._quantized_output:
            return self._model.predict(
                frame,
                classes=self._target_class_ids(),
            )

        import gc

        import cv2
        import numpy as np

        orig_height, orig_width = frame.shape[:2]
        resized = cv2.resize(frame, self._model.input_shape)
        nv12_data = self._model.bgr2nv12(resized)
        outputs = self._model.model.forward(
            np.expand_dims(nv12_data, axis=0)
        )
        tensor = (
            outputs[0].buffer.copy().astype(np.float32)
            * self._output_scale
        )
        del outputs
        gc.collect()

        tensor = np.squeeze(tensor)
        if tensor.ndim != 2:
            raise RuntimeError(f"不支持的 YOLO 输出形状：{tensor.shape}")
        if tensor.shape[0] < tensor.shape[1]:
            tensor = tensor.transpose(1, 0)
        if tensor.shape[1] < 5:
            raise RuntimeError(f"YOLO 输出维度不足：{tensor.shape}")

        boxes = tensor[:, :4]
        scores = tensor[:, 4:]
        max_scores = np.max(scores, axis=1)
        class_ids = np.argmax(scores, axis=1)

        mask = max_scores > self.conf_threshold
        target_class_ids = self._target_class_ids()
        if target_class_ids is not None:
            mask &= np.isin(class_ids, target_class_ids)

        filtered_boxes = boxes[mask]
        filtered_scores = max_scores[mask]
        filtered_ids = class_ids[mask]
        if len(filtered_boxes) == 0:
            return []

        x = filtered_boxes[:, 0] - filtered_boxes[:, 2] / 2
        y = filtered_boxes[:, 1] - filtered_boxes[:, 3] / 2
        width = filtered_boxes[:, 2]
        height = filtered_boxes[:, 3]
        nms_boxes = np.stack([x, y, width, height], axis=1)
        indices = cv2.dnn.NMSBoxes(
            nms_boxes.tolist(),
            filtered_scores.tolist(),
            self.conf_threshold,
            float(getattr(self._model, "iou_thres", 0.45)),
        )
        if len(indices) == 0:
            return []

        scale_x = orig_width / self._model.input_shape[0]
        scale_y = orig_height / self._model.input_shape[1]
        names = getattr(self._model, "names", {})
        results = []
        for index in np.asarray(indices).reshape(-1):
            box_x, box_y, box_width, box_height = nms_boxes[index]
            class_id = int(filtered_ids[index])
            results.append(
                {
                    "xyxy": [
                        int(box_x * scale_x),
                        int(box_y * scale_y),
                        int((box_x + box_width) * scale_x),
                        int((box_y + box_height) * scale_y),
                    ],
                    "conf": float(filtered_scores[index]),
                    "cls": class_id,
                    "name": str(names.get(class_id, class_id)),
                }
            )
        return results

    def _normalize_detections(
        self,
        raw_detections: Any,
        frame_width: int,
        frame_height: int,
    ) -> List[Dict[str, Any]]:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        normalized: List[Dict[str, Any]] = []

        for detection in raw_detections or []:
            class_name = str(
                detection.get(
                    "name",
                    detection.get("class_name", detection.get("cls", "unknown")),
                )
            )
            if (
                not self.draw_all_classes_debug
                and self.target_classes
                and class_name.strip().lower() not in self.target_classes
            ):
                continue

            confidence = float(
                detection.get("conf", detection.get("confidence", 0.0))
            )
            if confidence < self.conf_threshold:
                continue

            bbox = detection.get("xyxy", detection.get("bbox"))
            if bbox is None or len(bbox) != 4:
                continue

            x1, y1, x2, y2 = (int(round(float(value))) for value in bbox)
            x1 = max(0, min(frame_width - 1, x1))
            y1 = max(0, min(frame_height - 1, y1))
            x2 = max(0, min(frame_width, x2))
            y2 = max(0, min(frame_height, y2))
            if x2 <= x1 or y2 <= y1:
                continue

            normalized.append(
                {
                    "class_name": class_name,
                    "confidence": confidence,
                    "bbox": [x1, y1, x2, y2],
                    "bbox_format": "xyxy_pixel",
                    "source_width": frame_width,
                    "source_height": frame_height,
                    "timestamp": timestamp,
                }
            )

        return normalized

    def _worker_loop(self) -> None:
        with self._lock:
            self._running = True
            self._message = "loading"

        if not self._load_model():
            with self._lock:
                self._running = False
            return

        last_infer_started = 0.0
        last_result_time = 0.0
        last_log_time = 0.0
        total_inferences = 0

        try:
            while not self._stop_event.is_set():
                if not self._frame_event.wait(timeout=0.2):
                    continue
                if self._stop_event.is_set():
                    break

                wait_time = self.infer_interval - (
                    time.monotonic() - last_infer_started
                )
                if wait_time > 0:
                    self._stop_event.wait(wait_time)
                    continue

                with self._lock:
                    frame = self._pending_frame
                    self._pending_frame = None
                    self._frame_event.clear()
                    self._inference_busy = frame is not None

                if frame is None:
                    continue

                last_infer_started = time.monotonic()
                try:
                    frame_height, frame_width = frame.shape[:2]
                    raw_detections = self._predict_frame(frame)
                    detections = self._normalize_detections(
                        raw_detections,
                        frame_width,
                        frame_height,
                    )
                    completed_at = time.monotonic()
                    if last_result_time > 0:
                        instant_fps = 1.0 / max(
                            0.001,
                            completed_at - last_result_time,
                        )
                    else:
                        infer_seconds = completed_at - last_infer_started
                        instant_fps = 1.0 / max(
                            self.infer_interval,
                            infer_seconds,
                            0.001,
                        )
                    last_result_time = completed_at
                    total_inferences += 1

                    with self._lock:
                        if self._infer_fps <= 0:
                            self._infer_fps = instant_fps
                        else:
                            self._infer_fps = (
                                self._infer_fps * 0.7 + instant_fps * 0.3
                            )
                        self._detections = detections
                        self._last_count = len(detections)
                        self._error = ""
                        self._message = "running"
                        self._inference_busy = False
                        infer_fps = self._infer_fps

                    if (
                        total_inferences == 1
                        or completed_at - last_log_time >= 3.0
                    ):
                        self._log(
                            f"推理 FPS={infer_fps:.2f}, "
                            f"最近检测数量={len(detections)}"
                        )
                        last_log_time = completed_at
                except Exception as exc:
                    error = f"推理失败：{exc}"
                    with self._lock:
                        self._error = error
                        self._message = "error"
                        self._detections = []
                        self._last_count = 0
                        self._inference_busy = False
                    self._log(f"ERROR: {error}")
        finally:
            with self._lock:
                self._running = False
                self._inference_busy = False
                if self._stop_event.is_set():
                    self._message = "stopped"
            self._log("YOLO 推理线程已退出")

    def start(self) -> "YOLODetector":
        """异步加载模型并启动推理线程。"""
        if not self.enabled:
            self._log("YOLO 已关闭，摄像头图传保持运行")
            return self
        if self._thread is not None and self._thread.is_alive():
            return self

        self._stop_event.clear()
        self._frame_event.clear()
        with self._lock:
            self._running = True
            self._message = "starting"
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="yolo-detector",
            daemon=True,
        )
        self._thread.start()
        self._log("YOLO 推理线程已启动")
        return self

    def stop(self) -> None:
        """停止推理线程，不影响摄像头采集对象。"""
        self._stop_event.set()
        self._frame_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
            if thread.is_alive():
                self._log("YOLO 推理线程退出超时，将随进程结束")
        self._thread = None

        with self._lock:
            self._pending_frame = None
            self._inference_busy = False
            if not self.enabled:
                self._message = "off"
            elif not thread or not thread.is_alive():
                self._running = False
                self._model = None
                self._model_loaded = False

    def submit_frame(self, frame) -> bool:
        """非阻塞提交；推理忙时直接丢弃当前帧。"""
        if not self.enabled or frame is None:
            return False
        if not self._lock.acquire(blocking=False):
            return False
        try:
            if not self._running:
                return False
            if self._inference_busy:
                return False
            self._pending_frame = frame
        finally:
            self._lock.release()
        self._frame_event.set()
        return True

    def get_detections(self) -> List[Dict[str, Any]]:
        """返回最新检测结果的独立副本。"""
        with self._lock:
            return [
                {
                    **detection,
                    "bbox": list(detection["bbox"]),
                }
                for detection in self._detections
            ]

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            yolo_ok = (
                self.enabled
                and self._model_loaded
                and not self._error
            )
            return {
                "enabled": self.enabled,
                "ok": yolo_ok,
                "state": (
                    "OFF"
                    if not self.enabled
                    else "OK"
                    if yolo_ok
                    else "ERROR"
                ),
                "running": self._running,
                "model_path": self.model_path,
                "model_name": self.model_name,
                "infer_fps": round(self._infer_fps, 1),
                "last_count": self._last_count,
                "busy": self._inference_busy,
                "error": self._error,
                "message": self._message,
            }
